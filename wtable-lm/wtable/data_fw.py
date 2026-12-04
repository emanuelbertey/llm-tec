"""Phase 2 training data: FineWeb-Edu ``sample/100BT`` Parquet shards from shard 42 onward.

Contract:
  - Shards ``0..last_compile_shard_idx`` (= 41) built ``tables_fw.pt``; training must start at
    ``split_meta["train_start_shard"]`` (``sample/100BT/004_00002.parquet``, index 42) and never touch earlier shards.
  - Docs with ``len(text) < 200`` and docs whose SHA-256 matches a val/test doc are skipped (same filter as
    ``compile_scale_tpu._iter_parquet_doc_batches``).
  - The data position is ``(shard_idx, row)``: ``row`` is the raw Parquet row index inside the shard (before
    filtering), so a resume is deterministic. Each batch carries the position of the first doc that still has
    tokens left after that batch; resuming there repeats at most one partial doc and never skips data.
  - Multi-GPU: every rank reads the same shard and keeps rows with ``row % world_size == rank``.

Shards are downloaded ahead by a background thread (``prefetch_shards`` at a time) and deleted after use when they
were downloaded by this loader, so local disk stays at ~(prefetch_shards + 1) shards (~2 GB each).
"""

from __future__ import annotations

import hashlib
import queue
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Iterator

import torch

REPO_ID = "HuggingFaceFW/fineweb-edu"
SHARD_PREFIX = "sample/100BT/"
MIN_DOC_CHARS = 200
_ROW_BITS = 32  # pos_key = shard_idx << 32 | row


def pos_to_key(shard_idx: int, row: int) -> int:
    return (int(shard_idx) << _ROW_BITS) | int(row)


def key_to_pos(key: int) -> tuple[int, int]:
    return int(key) >> _ROW_BITS, int(key) & ((1 << _ROW_BITS) - 1)


def list_100bt_shards(cache_file: Path | None = None) -> list[str]:
    """Sorted ``sample/100BT/*.parquet`` paths (same order as Phase 1). Optionally cached to a text file."""
    if cache_file is not None and cache_file.exists():
        paths = [ln.strip() for ln in cache_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if paths:
            return paths
    from huggingface_hub import HfApi

    paths = sorted(
        p for p in HfApi().list_repo_files(REPO_ID, repo_type="dataset")
        if p.startswith(SHARD_PREFIX) and p.endswith(".parquet")
    )
    if not paths:
        raise RuntimeError(f"No {SHARD_PREFIX}*.parquet files found in {REPO_ID}")
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text("\n".join(paths) + "\n", encoding="utf-8")
    return paths


def resolve_train_shards(split_meta: dict, shards: list[str]) -> int:
    """Return the first trainable shard index and check it against ``split_meta`` (zero-leakage guard)."""
    start_path = split_meta["train_start_shard"]
    last_compile = int(split_meta["last_compile_shard_idx"])
    if start_path not in shards:
        raise RuntimeError(f"train_start_shard {start_path} not in the shard list")
    idx = shards.index(start_path)
    if idx != last_compile + 1:
        raise RuntimeError(f"shard list order changed: {start_path} is index {idx}, expected {last_compile + 1}")
    if "compile_shards" in split_meta:
        overlap = set(split_meta["compile_shards"]) & set(shards[idx:])
        if overlap:
            raise RuntimeError(f"compile shards inside the training range: {sorted(overlap)[:3]}")
    return idx


def doc_sha256(txt: str) -> bytes:
    return hashlib.sha256(txt.encode("utf-8")).digest()


# ---------------------------------------------------------------------------
# Shard files: local directory or HuggingFace download with prefetch + cleanup
# ---------------------------------------------------------------------------

class ShardFetcher:
    """Yields ``(shard_idx, local_path, owned)`` for shard indices ``[start, end)``, wrapping around to ``wrap_to``.

    A shard already present under ``local_dir`` (same relative path) is used as is and never deleted
    (``owned=False``). Missing shards are downloaded with ``hf_hub_download`` into ``local_dir`` (``owned=True``).
    """

    def __init__(
        self,
        shards: list[str],
        start_idx: int,
        local_dir: Path,
        prefetch_shards: int = 2,
        wrap_to: int | None = None,
        download_fn: Callable[[str, Path], Path] | None = None,
    ) -> None:
        self.shards = shards
        self.start_idx = start_idx
        self.wrap_to = start_idx if wrap_to is None else wrap_to
        self.local_dir = local_dir
        self.download_fn = download_fn or _hf_download
        self.q: queue.Queue[tuple[int, Path, bool] | BaseException | None] = queue.Queue(maxsize=max(1, prefetch_shards))
        self.stop_ev = threading.Event()
        self.th = threading.Thread(target=self._worker, daemon=True)
        self.th.start()

    def _order(self) -> Iterator[int]:
        i = self.start_idx
        while True:
            yield i
            i += 1
            if i >= len(self.shards):
                print(f"[data] shard list exhausted; wrapping to shard {self.wrap_to}", flush=True)
                i = self.wrap_to

    def _worker(self) -> None:
        try:
            for s_idx in self._order():
                if self.stop_ev.is_set():
                    return
                rel = self.shards[s_idx]
                local = self.local_dir / rel
                owned = False
                if not local.exists():
                    for attempt in range(8):
                        try:
                            t0 = time.perf_counter()
                            local = self.download_fn(rel, self.local_dir)
                            mb = local.stat().st_size / 2**20
                            print(f"[data] downloaded {rel} ({mb:.0f} MiB, {time.perf_counter() - t0:.0f}s)", flush=True)
                            break
                        except Exception as e:  # network hiccups: back off and retry
                            if self.stop_ev.is_set():
                                return
                            wait_s = min(120, 5 * 2**attempt)
                            print(f"[data] download retry {attempt + 1} for {rel} in {wait_s}s: {e}", flush=True)
                            time.sleep(wait_s)
                    else:
                        raise RuntimeError(f"failed to download {rel}")
                    owned = True
                while not self.stop_ev.is_set():
                    try:
                        self.q.put((s_idx, local, owned), timeout=1.0)
                        break
                    except queue.Full:
                        continue
                if self.stop_ev.is_set():
                    return
        except BaseException as e:
            self.q.put(e)

    def __iter__(self) -> Iterator[tuple[int, Path, bool]]:
        while True:
            item = self.q.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise RuntimeError(f"shard fetcher failed: {item}") from item
            yield item

    def close(self) -> None:
        self.stop_ev.set()


def _hf_download(rel: str, local_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=REPO_ID, filename=rel, repo_type="dataset", local_dir=str(local_dir)))


def iter_shard_rows(
    path: Path, start_row: int = 0, batch_size: int = 2048, text_col: str = "text", score_col: str | None = None
) -> Iterator[tuple]:
    """Yield ``(row, text)`` (or ``(row, text, score)`` with ``score_col``) for raw rows ``>= start_row``,
    jumping straight to the right row group."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    try:
        md = pf.metadata
        rg_start = 0
        first_rg = md.num_row_groups
        for rg in range(md.num_row_groups):
            n = md.row_group(rg).num_rows
            if rg_start + n > start_row:
                first_rg = rg
                break
            rg_start += n
        if first_rg >= md.num_row_groups:
            return
        row = rg_start
        cols = [text_col] + ([score_col] if score_col else [])
        for batch in pf.iter_batches(batch_size=batch_size, columns=cols, row_groups=range(first_rg, md.num_row_groups)):
            texts = batch.column(0).to_pylist()
            scores = batch.column(1).to_pylist() if score_col else None
            for i, txt in enumerate(texts):
                if row >= start_row:
                    yield (row, txt, scores[i]) if score_col else (row, txt)
                row += 1
    finally:
        del pf
        pa.default_memory_pool().release_unused()


def iter_train_docs(
    fetcher: Iterator[tuple[int, Path, bool]],
    start_pos: tuple[int, int],
    rank: int,
    world_size: int,
    excluded_sha256: set[bytes],
    delete_owned: bool = True,
    min_int_score: int = 0,
) -> Iterator[tuple[int, str]]:
    """Yield ``(pos_key, text)`` for this rank's eligible docs from ``start_pos`` on.

    ``min_int_score > 0`` keeps only FineWeb-Edu docs with ``int_score >= min_int_score`` (e.g. 4 = top ~11% of tokens).
    """
    start_shard, start_row = start_pos
    first = True
    for s_idx, path, owned in fetcher:
        row0 = start_row if (first and s_idx == start_shard) else 0
        first = False
        rows = iter_shard_rows(path, row0, score_col="int_score") if min_int_score > 0 else iter_shard_rows(path, row0)
        for item in rows:
            row, txt = item[0], item[1]
            if row % world_size != rank:
                continue
            if min_int_score > 0 and (item[2] is None or int(item[2]) < min_int_score):
                continue
            if not txt or len(txt) < MIN_DOC_CHARS:
                continue
            if excluded_sha256 and doc_sha256(txt) in excluded_sha256:
                continue
            yield pos_to_key(s_idx, row), txt
        if owned and delete_owned:
            try:
                path.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Auxiliary sources mixed into the stream (cooldown data experiments)
# ---------------------------------------------------------------------------

# name -> (repo, parquet files, text column, max raw row (rows above are held out for eval) or None)
AUX_PRESETS: dict[str, tuple[str, list[str], str, int | None]] = {
    # Cosmopedia v2 (SmolLM corpus): synthetic textbooks/stories written by Mixtral = "distilled" data.
    "cosmo": ("HuggingFaceTB/smollm-corpus", ["cosmopedia-v2/train-00000-of-00104.parquet"], "text", 360_000),
    # English Wikipedia 2023-11 (file 00000 is kept for the held-out eval set).
    "wiki": ("wikimedia/wikipedia", ["20231101.en/train-00001-of-00041.parquet", "20231101.en/train-00002-of-00041.parquet"], "text", None),
}


def aux_local_path(name: str, local_dir: Path, i: int = 0) -> Path:
    return local_dir / AUX_PRESETS[name][1][i]


def iter_aux_docs(name: str, local_dir: Path, rank: int, world_size: int, excluded_sha256: set[bytes]) -> Iterator[str]:
    """Endless loop over a preset's files (downloaded on first use), rank-sharded by row like the main stream."""
    repo, files, col, max_row = AUX_PRESETS[name]
    while True:
        for rel in files:
            path = local_dir / rel
            if not path.exists():
                from huggingface_hub import hf_hub_download

                path = Path(hf_hub_download(repo_id=repo, filename=rel, repo_type="dataset", local_dir=str(local_dir)))
            for row, txt in iter_shard_rows(path, 0, text_col=col):
                if max_row is not None and row >= max_row:
                    break
                if row % world_size != rank or not txt or len(txt) < MIN_DOC_CHARS:
                    continue
                if excluded_sha256 and doc_sha256(txt) in excluded_sha256:
                    continue
                yield txt


def mix_docs(main: Iterator[tuple[int, str]], aux: list[tuple[str, Iterator[str], float]], stats: dict | None = None
             ) -> Iterator[tuple[int, str]]:
    """Interleave aux docs so each aux source gets ~its ``share`` of characters (deterministic deficit rule).

    Aux docs carry the main stream's latest position key: a resume restarts the main stream exactly and the aux
    streams from their start (fine for single-session cooldowns).
    """
    chars = {"main": 0, **{n: 0 for n, _, _ in aux}}
    last_key = None
    while True:
        total = max(1, sum(chars.values()))
        pick = None
        for n, it, share in aux:
            if chars[n] < share * total:
                pick = (n, it)
                break
        if pick is None or last_key is None:
            last_key, txt = next(main)
            chars["main"] += len(txt)
            yield last_key, txt
        else:
            txt = next(pick[1])
            chars[pick[0]] += len(txt)
            yield last_key, txt
        if stats is not None:
            stats.update(chars)


# ---------------------------------------------------------------------------
# Packed [B, L + 1] batches on a background thread
# ---------------------------------------------------------------------------

class ParquetBatchLoader:
    """Background tokenizer thread producing ``(batch[B, L+1] int64, resume_pos_key)``.

    Packing matches the Phase 0 loader: ``[eos] + doc`` concatenated, windows of ``L + 1`` with stride ``L``.
    ``resume_pos_key`` is the position of the doc that owns the first token not yet emitted.
    """

    def __init__(
        self,
        tokenizer,
        doc_iter: Iterator[tuple[int, str]],
        batch_size: int,
        seq_len: int,
        eos_id: int = 0,
        encode_docs: int = 128,
        queue_size: int = 16,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.doc_iter = doc_iter
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.eos_id = eos_id
        self.encode_docs = encode_docs
        self.on_close = on_close
        self.q: queue.Queue[tuple[torch.Tensor, int]] = queue.Queue(maxsize=queue_size)
        self.stop_ev = threading.Event()
        self.exc: BaseException | None = None
        self.th = threading.Thread(target=self._worker, daemon=True)
        self.th.start()

    def _worker(self) -> None:
        try:
            stride = self.seq_len
            win = self.seq_len + 1
            needed = (self.batch_size - 1) * stride + win
            tok_buf: list[int] = []
            marks: deque[tuple[int, int]] = deque()  # (absolute token index where the doc starts, pos_key)
            consumed = 0  # absolute index of tok_buf[0]
            pend_keys: list[int] = []
            pend_txt: list[str] = []

            def _flush() -> None:
                encs = self.tokenizer.encode_batch(pend_txt)
                for key, enc in zip(pend_keys, encs):
                    if enc.ids:
                        marks.append((consumed + len(tok_buf), key))
                        tok_buf.append(self.eos_id)
                        tok_buf.extend(enc.ids)
                pend_keys.clear()
                pend_txt.clear()

            for key, txt in self.doc_iter:
                if self.stop_ev.is_set():
                    return
                pend_keys.append(key)
                pend_txt.append(txt)
                if len(pend_txt) < self.encode_docs:
                    continue
                _flush()
                while len(tok_buf) >= needed:
                    seqs = [tok_buf[b * stride : b * stride + win] for b in range(self.batch_size)]
                    adv = self.batch_size * stride
                    del tok_buf[:adv]
                    consumed += adv
                    while len(marks) >= 2 and marks[1][0] <= consumed:
                        marks.popleft()
                    resume_key = marks[0][1]
                    batch_t = torch.tensor(seqs, dtype=torch.int64)
                    while not self.stop_ev.is_set():
                        try:
                            self.q.put((batch_t, resume_key), timeout=0.5)
                            break
                        except queue.Full:
                            continue
                    if self.stop_ev.is_set():
                        return
            raise RuntimeError("training document stream ended unexpectedly")
        except BaseException as e:
            self.exc = e
            raise

    def next_batch(self) -> tuple[torch.Tensor, int]:
        while True:
            if self.exc is not None:
                raise RuntimeError(f"data worker failed: {self.exc}") from self.exc
            if not self.th.is_alive() and self.q.empty():
                raise RuntimeError("data worker exited unexpectedly")
            try:
                return self.q.get(timeout=60.0)
            except queue.Empty:
                continue

    def close(self) -> None:
        self.stop_ev.set()
        if self.on_close is not None:
            self.on_close()
        self.th.join(timeout=30.0)
        if not self.th.is_alive():
            close_fn = getattr(self.doc_iter, "close", None)
            if close_fn is not None:
                close_fn()  # runs iter_shard_rows' finally -> releases the open Parquet file


def build_train_loader(
    tokenizer,
    split_meta: dict,
    excluded_docs: list[str],
    start_pos: tuple[int, int] | None,
    rank: int,
    world_size: int,
    batch_size: int,
    seq_len: int,
    data_dir: Path,
    prefetch_shards: int = 2,
    shard_list_cache: Path | None = None,
    eos_id: int = 0,
    shards: list[str] | None = None,
    download_fn: Callable[[str, Path], Path] | None = None,
    min_int_score: int = 0,
    aux: list[tuple[str, float]] | None = None,
    aux_dir: Path | None = None,
    mix_stats: dict | None = None,
) -> tuple[ParquetBatchLoader, tuple[int, int]]:
    """Wire shard list -> fetcher -> doc filter -> packer. Returns the loader and the effective start position."""
    shards = shards if shards is not None else list_100bt_shards(shard_list_cache)
    first_train = resolve_train_shards(split_meta, shards)
    if start_pos is None:
        start_pos = (first_train, 0)
    if start_pos[0] < first_train:
        raise RuntimeError(f"start shard {start_pos[0]} is inside the compile range (< {first_train})")
    excluded = {doc_sha256(d) for d in excluded_docs}
    fetcher = ShardFetcher(shards, start_pos[0], data_dir, prefetch_shards=prefetch_shards, wrap_to=first_train,
                           download_fn=download_fn)
    docs = iter_train_docs(fetcher, start_pos, rank, world_size, excluded, min_int_score=min_int_score)
    if aux:
        streams = [(n, iter_aux_docs(n, aux_dir or data_dir, rank, world_size, excluded), float(sh)) for n, sh in aux]
        docs = mix_docs(docs, streams, mix_stats)
    loader = ParquetBatchLoader(tokenizer, docs, batch_size, seq_len, eos_id=eos_id, on_close=fetcher.close)
    return loader, start_pos
