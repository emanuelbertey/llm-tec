"""FineWeb-Edu (sample-10BT) stream compiler for Hybrid Sparse-Table LM.

Runs Kaggle Kernel 0 prep pipeline cleanly within T4 VRAM and ~30GB RAM limits:
  0A. Extract non-overlapping val (2,000 docs), test (2,000 docs), and BPE train (50,000 docs);
      immediately touch ``--ready-file`` so GPU 0 can benchmark Qwen/Qwen3.5-0.8B concurrently.
  0B. Train ByteLevel BPE tokenizer (V=32,768, <|eos|>=0).
  0C. Build PPMI + SVD-128 embeddings + GPU k-means synsets (S=128) & concepts (C=16,384).
  0D. Stream up to 1.0B train tokens (strictly after val/test) using GPU 2-row Count-Min
      Sketches (cms >= 3) + batched GPU deduplication + disk shard compaction across
      11 static/concept/phrase channels -> ``tables_fw.pt``.
  0E. Compile encyclopedic ``world_facts_fw.txt`` (>=2,500 lines) & generate 30-fact test specs,
      then evaluate 0-GD PureSparse BPB on the identical val/test splits.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import queue
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import numpy as np
import torch

if TYPE_CHECKING:
    from tokenizers import Tokenizer

from eval_common import compute_bpb_metrics, load_jsonl_docs, pack_eval_blocks
from hash_ops import (
    CHAN_CONCEPT_PAIR,
    CHAN_NG3,
    CHAN_NG4,
    CHAN_NG5,
    CHAN_NG6,
    CHAN_SKIP2,
    CHAN_SKIP3,
    CHAN_SKIP_TRI,
    CHAN_SYN4,
    encode_count_u8_np,
    encode_prob_u8_np,
    hash_ng6_pt,
    hash_pack4_pt,
    probe_insert_unique_np,
    splitmix64_pt,
)
from kb_fw import compile_kb_rules, write_kb_files
from sparse_engine import HASHED_TABLE_SPECS, SparseTableBankFW, TableConfig


PAIR_SALT = -5139620278493026123  # int64 random odd salt for (ctx_hash, next_tok) keys
BLOOM_SALT2 = 7249183047519234811  # second independent SplitMix salt
BLOOM_CHAN_SALTS = (-8123491823019283711 + i * 1140071481932319848 for i in range(16))
SHARD_FLUSH_ROWS = 4_000_000  # ~56 MB per channel before shard compaction

_CHAN_SEED = {
    ch: (-8123491823019283711 + idx * 1140071481932319848) & 0x7FFFFFFFFFFFFFFF
    for idx, ch in enumerate((
        "ng3", "ng4", "ng5", "ng6", "skip2", "skip3", "skip_tri", "syn4", "concept_pair"
    ))
}

CORPUS_HASHED_CHANS = (
    "ng3",
    "ng4",
    "ng5",
    "ng6",
    "skip2",
    "skip3",
    "skip_tri",
    "syn4",
    "concept_pair",
)
ALL_CORPUS_CHANS = ("ng2", "syn3") + CORPUS_HASHED_CHANS


def _pick_device(spec: str) -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    if spec == "auto":
        return torch.device(f"cuda:{torch.cuda.device_count() - 1}")
    if spec.startswith("cuda:"):
        idx = int(spec.split(":", 1)[1])
        if idx >= torch.cuda.device_count():
            return torch.device("cuda:0")
    return torch.device(spec)


# ---------------------------------------------------------------------------
# Phase 0A & 0B: Dataset Split Extraction + BPE-32k Training
# ---------------------------------------------------------------------------

def _iter_fineweb_eligible(start_raw_idx: int = 0) -> Iterator[tuple[int, str]]:
    """Yield ``(raw_stream_idx, text)`` for FineWeb-Edu sample-10BT docs with len >= 200."""
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    for raw_idx, row in enumerate(ds):
        if raw_idx < start_raw_idx:
            continue
        txt = row.get("text", "")
        if txt and len(txt) >= 200:
            yield raw_idx, txt


def extract_splits(
    ckpt_dir: Path,
    tmp_dir: Path,
    n_val: int,
    n_test: int,
    n_bpe: int,
    ready_file: Path | None,
) -> tuple[Path, int]:
    """Stream initial non-overlapping val, test, and BPE-train corpora."""
    val_p = ckpt_dir / "val_docs.jsonl"
    test_p = ckpt_dir / "test_docs.jsonl"
    bpe_p = tmp_dir / "bpe_train.txt"

    if val_p.exists() and test_p.exists() and (ckpt_dir / "split_meta.json").exists():
        meta = json.loads((ckpt_dir / "split_meta.json").read_text(encoding="utf-8"))
        if ready_file:
            ready_file.touch()
        return bpe_p, int(meta["train_start_raw_idx"])

    t0 = time.perf_counter()
    print(f"[prep] extracting val={n_val}, test={n_test}, bpe={n_bpe} from FineWeb-Edu ...", flush=True)
    vf = open(val_p, "w", encoding="utf-8")
    tf = open(test_p, "w", encoding="utf-8")
    bf = open(bpe_p, "w", encoding="utf-8")

    cnt = 0
    train_start_raw_idx = 0
    need_splits = n_val + n_test
    total_need = need_splits + n_bpe
    try:
        for raw_idx, txt in _iter_fineweb_eligible(0):
            if cnt < n_val:
                vf.write(json.dumps({"text": txt}, ensure_ascii=False) + "\n")
            elif cnt < need_splits:
                tf.write(json.dumps({"text": txt}, ensure_ascii=False) + "\n")
                if cnt + 1 == need_splits:
                    train_start_raw_idx = raw_idx + 1
                    vf.close()
                    tf.close()
                    if ready_file:
                        ready_file.parent.mkdir(parents=True, exist_ok=True)
                        ready_file.touch()
                        print(f"[prep] val/test splits ready in {time.perf_counter()-t0:.1f}s -> signaled {ready_file}", flush=True)
            else:
                bf.write(txt.replace("\n", " ") + "\n")
            cnt += 1
            if cnt >= total_need:
                break
    finally:
        for fp in (vf, tf, bf):
            if not fp.closed:
                fp.close()

    print(f"[prep] wrote {cnt} split/bpe docs in {time.perf_counter()-t0:.1f}s (train_start_raw_idx={train_start_raw_idx})", flush=True)
    return bpe_p, train_start_raw_idx


def train_bpe32k(bpe_txt: Path, ckpt_dir: Path, vocab_size: int = 32768) -> Tokenizer:
    """Train ByteLevel BPE tokenizer with <|eos|> == 0."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok_path = ckpt_dir / "bpe32k.json"
    if tok_path.exists():
        return Tokenizer.from_file(str(tok_path))

    t0 = time.perf_counter()
    print(f"[prep] training ByteLevel BPE (V={vocab_size}) on {bpe_txt} ...", flush=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|eos|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train([str(bpe_txt)], trainer=trainer)
    assert tok.token_to_id("<|eos|>") == 0, "Expected <|eos|> ID == 0"
    assert tok.get_vocab_size() == vocab_size, f"Expected vocab {vocab_size}, got {tok.get_vocab_size()}"
    tok.save(str(tok_path))
    print(f"[prep] saved {tok_path} in {time.perf_counter()-t0:.1f}s", flush=True)
    return tok


# ---------------------------------------------------------------------------
# Phase 0C: PPMI + SVD-128 + GPU K-Means Synsets (128) & Concepts (16,384)
# ---------------------------------------------------------------------------

def _gpu_kmeans(
    emb_norm: torch.Tensor,
    n_clusters: int,
    n_iters: int,
    init_idx: torch.Tensor | None = None,
    batch_rows: int = 4096,
) -> torch.Tensor:
    """Cosine/L2 mini-batched k-means on GPU (fp16 matmul safe for C=16,384 on T4)."""
    v, d = emb_norm.shape
    dev = emb_norm.device
    emb_f16 = emb_norm.to(torch.float16 if dev.type == "cuda" else torch.float32)

    if init_idx is None:
        perm = torch.randperm(v, device=dev)[:n_clusters]
    else:
        perm = init_idx[:n_clusters]
    centroids = emb_f16[perm].clone()
    centroids = centroids / centroids.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    assign = torch.zeros(v, dtype=torch.int64, device=dev)
    for _ in range(n_iters):
        new_c = torch.zeros((n_clusters, d), dtype=torch.float32, device=dev)
        cnt_c = torch.zeros((n_clusters, 1), dtype=torch.float32, device=dev)
        for s in range(0, v, batch_rows):
            e = min(v, s + batch_rows)
            sim = emb_f16[s:e] @ centroids.t()
            best = sim.argmax(dim=-1)
            assign[s:e] = best
            new_c.index_add_(0, best, emb_norm[s:e].to(torch.float32))
            cnt_c.index_add_(0, best, torch.ones((e - s, 1), dtype=torch.float32, device=dev))
        valid = cnt_c.squeeze(-1) > 0
        normed = new_c[valid] / new_c[valid].norm(dim=-1, keepdim=True).clamp(min=1e-6)
        centroids[valid] = normed.to(centroids.dtype)
    return assign


def build_semantic_geometry(
    tokenizer: Tokenizer,
    train_start_raw_idx: int,
    n_svd_docs: int,
    cfg: TableConfig,
    ckpt_dir: Path,
    dev: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute SVD-128, token rarity, synsets, concepts, sparse concept_A, and concept_emit."""
    import scipy.sparse as sp
    from sklearn.utils.extmath import randomized_svd

    t0 = time.perf_counter()
    v = cfg.vocab_size
    c_num = cfg.concept_size
    print(f"[prep] building SVD-128 & k-means (S={cfg.syn_size}, C={c_num}) over {n_svd_docs} train docs ...", flush=True)

    uni_cnt = np.zeros(v, dtype=np.int64)
    # GPU sparse pair collector for symmetric window-2 co-occurrences.
    row_chunks: list[np.ndarray] = []
    col_chunks: list[np.ndarray] = []
    cnt_chunks: list[np.ndarray] = []

    buf_docs: list[str] = []
    seen = 0
    for _, txt in _iter_fineweb_eligible(train_start_raw_idx):
        buf_docs.append(txt)
        seen += 1
        if len(buf_docs) >= 2048 or seen >= n_svd_docs:
            encs = tokenizer.encode_batch(buf_docs)
            buf_docs.clear()
            flat_list: list[int] = []
            for enc in encs:
                flat_list.append(0)
                flat_list.extend(enc.ids)
            arr_t = torch.tensor(flat_list, dtype=torch.int64, device=dev)
            uni_cnt += np.bincount(arr_t.clamp(0, v - 1).cpu().numpy(), minlength=v)

            # Symmetric window offsets 1 & 2 strictly inside same doc (token != 0).
            valid_1 = (arr_t[:-1] > 0) & (arr_t[1:] > 0)
            a1, b1 = arr_t[:-1][valid_1], arr_t[1:][valid_1]
            valid_2 = (arr_t[:-2] > 0) & (arr_t[2:] > 0) & (arr_t[1:-1] > 0)
            a2, b2 = arr_t[:-2][valid_2], arr_t[2:][valid_2]
            ra = torch.cat([a1, b1, a2, b2])
            cb = torch.cat([b1, a1, b2, a2])
            pair_key = (ra << 16) | cb
            u_pk, u_cnt = torch.unique(pair_key, return_counts=True)
            keep = u_cnt >= 1
            row_chunks.append(((u_pk[keep] >> 16) & 0xFFFF).cpu().numpy().astype(np.int32))
            col_chunks.append((u_pk[keep] & 0xFFFF).cpu().numpy().astype(np.int32))
            cnt_chunks.append(u_cnt[keep].cpu().numpy().astype(np.float32))
        if seen >= n_svd_docs:
            break

    rows = np.concatenate(row_chunks)
    cols = np.concatenate(col_chunks)
    vals = np.concatenate(cnt_chunks)
    del row_chunks, col_chunks, cnt_chunks

    cooc = sp.csr_matrix((vals, (rows, cols)), shape=(v, v), dtype=np.float32)
    cooc.sum_duplicates()
    # Filter ultra-rare noise pairs before PPMI.
    cooc.data[cooc.data < 3.0] = 0.0
    cooc.eliminate_zeros()

    row_sum = np.asarray(cooc.sum(axis=1)).ravel().astype(np.float64) + 1e-9
    total_co = float(row_sum.sum())
    coo = cooc.tocoo()
    pmi = np.log((coo.data.astype(np.float64) * total_co) / (row_sum[coo.row] * row_sum[coo.col]))
    ppmi_data = np.maximum(pmi, 0.0).astype(np.float32)
    ppmi = sp.csr_matrix((ppmi_data, (coo.row, coo.col)), shape=(v, v), dtype=np.float32)
    ppmi.eliminate_zeros()

    u, s, _ = randomized_svd(ppmi, n_components=128, n_iter=4, random_state=42)
    svd_emb = (u * np.sqrt(np.maximum(s, 1e-8))[None, :]).astype(np.float32)
    norms = np.linalg.norm(svd_emb, axis=1, keepdims=True)
    svd_norm = np.where(norms > 1e-8, svd_emb / np.maximum(norms, 1e-8), 0.0).astype(np.float32)
    np.save(ckpt_dir / "svd128.npy", svd_norm)

    # Token rarity score log((N + 1) / (cnt + 1)).
    tot_uni = float(uni_cnt.sum())
    tok_rarity = np.log((tot_uni + 1.0) / (uni_cnt.astype(np.float64) + 1.0)).astype(np.float32)

    # GPU cosine k-means for synsets (128) & concepts (16,384).
    emb_t = torch.from_numpy(svd_norm).to(dev)
    syn_init = torch.tensor(np.argsort(-uni_cnt)[: cfg.syn_size], dtype=torch.int64, device=dev)
    syn_of_tok = _gpu_kmeans(emb_t, cfg.syn_size, n_iters=25, init_idx=syn_init).cpu().numpy().astype(np.int16)

    con_init = torch.tensor(np.argsort(-uni_cnt)[:c_num], dtype=torch.int64, device=dev)
    concept_of_tok = _gpu_kmeans(emb_t, c_num, n_iters=10, init_idx=con_init).cpu().numpy().astype(np.int16)

    # Sparse concept emission [C, k_concept_emit] & concept graph A [C, k_concept_nbrs].
    emit_tok = np.full((c_num, cfg.k_concept_emit), -1, dtype=np.int16)
    emit_val = np.zeros((c_num, cfg.k_concept_emit), dtype=np.uint8)
    members: list[list[int]] = [[] for _ in range(c_num)]
    for tid in range(v):
        members[int(concept_of_tok[tid])].append(tid)
    for cid in range(c_num):
        tids = members[cid]
        if not tids:
            continue
        tids.sort(key=lambda t: int(uni_cnt[t]), reverse=True)
        top_t = tids[: cfg.k_concept_emit]
        w = np.array([max(1, int(uni_cnt[t])) for t in top_t], dtype=np.float64)
        w = w / w.sum()
        emit_tok[cid, : len(top_t)] = np.asarray(top_t, dtype=np.int16)
        emit_val[cid, : len(top_t)] = encode_prob_u8_np(w)

    # Sparse M^T @ ppmi @ M cleanly avoids any [C, C] dense memory spike.
    m_mat = sp.csr_matrix(
        (np.ones(v, dtype=np.float32), (np.arange(v, dtype=np.int32), concept_of_tok.astype(np.int32))),
        shape=(v, c_num),
    )
    c_graph = (m_mat.T @ ppmi @ m_mat).tocsr()
    c_graph.setdiag(0.0)
    c_graph.eliminate_zeros()

    k_nbr = cfg.k_concept_nbrs
    a_idx = np.full((c_num, k_nbr), -1, dtype=np.int16)
    a_val = np.zeros((c_num, k_nbr), dtype=np.uint8)
    indptr, indices, data = c_graph.indptr, c_graph.indices, c_graph.data
    for cid in range(c_num):
        st, en = indptr[cid], indptr[cid + 1]
        if en <= st:
            continue
        row_c = indices[st:en]
        row_w = data[st:en]
        if row_w.size > k_nbr:
            top_p = np.argpartition(-row_w, k_nbr - 1)[:k_nbr]
            row_c, row_w = row_c[top_p], row_w[top_p]
        order = np.argsort(-row_w)
        row_c, row_w = row_c[order], row_w[order]
        w_norm = row_w / max(float(row_w[0]), 1e-6)
        a_idx[cid, : len(row_c)] = row_c.astype(np.int16)
        a_val[cid, : len(row_c)] = np.clip(np.rint(w_norm * 255.0), 1, 255).astype(np.uint8)

    del emb_t, cooc, ppmi, c_graph
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"[prep] SVD+kmeans+concept_A built in {time.perf_counter()-t0:.1f}s "
        f"(concept_A nz={int((a_idx >= 0).sum()):,})",
        flush=True,
    )
    return svd_norm, tok_rarity, syn_of_tok, concept_of_tok, a_idx, a_val, emit_tok, emit_val


# ---------------------------------------------------------------------------
# Phase 0D: 1.0B-Token Streaming Compiler (GPU Bloom Cascade + 32-Part Merge)
# ---------------------------------------------------------------------------

DTYPE_REC = np.dtype([("k", "<u8"), ("t", "<i2"), ("c", "<u4")], align=False)


def _dedup_pairs_gpu_weighted(
    keys_i64: torch.Tensor,
    nxt_i64: torch.Tensor,
    cnts_i64: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lexicographically collapse duplicate ``(key, nxt)`` summing counts on GPU."""
    if keys_i64.numel() == 0:
        dev = keys_i64.device
        return (
            torch.empty(0, dtype=torch.int64, device=dev),
            torch.empty(0, dtype=torch.int64, device=dev),
            torch.empty(0, dtype=torch.int64, device=dev),
        )
    p1 = torch.argsort(nxt_i64)
    k1 = keys_i64[p1]
    n1 = nxt_i64[p1]
    c1 = cnts_i64[p1]
    p2 = torch.argsort(k1, stable=True)
    k2 = k1[p2]
    n2 = n1[p2]
    c2 = c1[p2]

    is_new = torch.ones_like(k2, dtype=torch.bool)
    if k2.numel() > 1:
        is_new[1:] = (k2[1:] != k2[:-1]) | (n2[1:] != n2[:-1])
    u_k = k2[is_new]
    u_n = n2[is_new]
    grp = torch.cumsum(is_new.to(torch.int64), dim=0) - 1
    u_cnt = torch.zeros(u_k.numel(), dtype=torch.int64, device=keys_i64.device)
    u_cnt.scatter_add_(0, grp, c2.to(torch.int64))
    u_cnt = torch.clamp(u_cnt, max=0xFFFFFFFF)
    return u_k, u_n, u_cnt


def _dedup_pairs_gpu(
    keys_i64: torch.Tensor,
    nxt_i64: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lexicographically collapse duplicate unweighted ``(key, nxt)`` pairs on GPU."""
    if keys_i64.numel() == 0:
        dev = keys_i64.device
        return (
            torch.empty(0, dtype=torch.int64, device=dev),
            torch.empty(0, dtype=torch.int64, device=dev),
            torch.empty(0, dtype=torch.int64, device=dev),
        )
    ones = torch.ones(keys_i64.numel(), dtype=torch.int64, device=keys_i64.device)
    return _dedup_pairs_gpu_weighted(keys_i64, nxt_i64, ones)


class _BloomCascadeGPU:
    """Lock-free 2-stage byte-array GPU Bloom cascade (0.13% FP across 800M keys).

    Stage 1 holds ``4 x 2^30`` byte slots (4 GiB total when T4 VRAM >= 11 GiB) and
    Stage 2 holds ``3 x 2^29`` byte slots (1.5 GiB total). Each tensor stays strictly
    <= 2^30 elements (< INT32_MAX) and uses idempotent ``arr[idx] = True`` byte writes
    with zero atomic-write race conditions.
    """

    def __init__(self, dev: torch.device) -> None:
        self.dev = dev
        s1_bits = 24
        s2_bits = 23
        if dev.type == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info(dev)
            if free_bytes >= 11 * (1024 ** 3):
                s1_bits, s2_bits = 30, 29
            elif free_bytes >= 6 * (1024 ** 3):
                s1_bits, s2_bits = 29, 28
            elif free_bytes >= 3 * (1024 ** 3):
                s1_bits, s2_bits = 28, 27
        self.mask1 = (1 << s1_bits) - 1
        self.mask2 = (1 << s2_bits) - 1
        self.s1 = [torch.zeros(1 << s1_bits, dtype=torch.bool, device=dev) for _ in range(4)]
        self.s2 = [torch.zeros(1 << s2_bits, dtype=torch.bool, device=dev) for _ in range(3)]
        gib = (4 * (1 << s1_bits) + 3 * (1 << s2_bits)) / (1024 ** 3)
        print(f"[compile] allocated GPU Bloom cascade ({gib:.2f} GiB, s1=2^{s1_bits} x4, s2=2^{s2_bits} x3)", flush=True)

    def filter_and_update(
        self,
        chan_seed: int,
        u_k: torch.Tensor,
        u_n: torch.Tensor,
        u_cnt: torch.Tensor,
    ) -> torch.Tensor:
        """Return boolean mask of pairs reaching cumulative count >= 3."""
        if u_k.numel() == 0:
            return torch.zeros(0, dtype=torch.bool, device=u_k.device)

        h_a = splitmix64_pt(u_k ^ ((u_n + 1) * PAIR_SALT) ^ chan_seed)
        h_b = splitmix64_pt(h_a ^ BLOOM_SALT2)

        idx1 = (
            h_a & self.mask1,
            (h_a >> 30) & self.mask1,
            h_b & self.mask1,
            (h_b >> 30) & self.mask1,
        )
        idx2 = (
            ((h_a >> 10) ^ h_b) & self.mask2,
            ((h_b >> 10) ^ (h_a >> 20)) & self.mask2,
            ((h_a >> 33) ^ (h_b >> 33)) & self.mask2,
        )

        in1 = self.s1[0][idx1[0]] & self.s1[1][idx1[1]] & self.s1[2][idx1[2]] & self.s1[3][idx1[3]]
        in2 = self.s2[0][idx2[0]] & self.s2[1][idx2[1]] & self.s2[2][idx2[2]]

        c1 = u_cnt == 1
        c2 = u_cnt == 2
        c3 = u_cnt >= 3

        # Pairs reaching total count >= 3 survive into CPU shard accumulation.
        keep = c3 | (c2 & in1) | (c1 & in2)

        # Update Seen-1 and Seen-2 idempotently.
        need_s1 = c3 | c2 | (c1 & (~in1) & (~in2))
        need_s2 = c3 | c2 | (c1 & in1 & (~in2))
        if bool(need_s1.any()):
            for arr, idx in zip(self.s1, idx1):
                arr[idx[need_s1]] = True
        if bool(need_s2.any()):
            for arr, idx in zip(self.s2, idx2):
                arr[idx[need_s2]] = True

        return keep


def _dedup_pairs_np(
    keys: np.ndarray,
    toks: np.ndarray,
    cnts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lexicographically merge duplicate ``(key, tok)`` arrays summing ``cnts`` in NumPy."""
    if keys.size == 0:
        return keys, toks, cnts
    order = np.lexsort((toks.astype(np.int32), keys))
    k = keys[order]
    t = toks[order]
    c = cnts[order].astype(np.uint64)

    is_new = np.empty(k.size, dtype=bool)
    is_new[0] = True
    is_new[1:] = (k[1:] != k[:-1]) | (t[1:] != t[:-1])
    starts = np.flatnonzero(is_new)
    summed = np.add.reduceat(c, starts)
    return k[starts], t[starts], np.clip(summed, 0, 0xFFFFFFFF).astype(np.uint32)


class _PartitionedShardCollector:
    """Hash-partitioned raw binary shard collector with GPU pre-dedup (bounded <3.5 GB RAM)."""

    def __init__(
        self,
        tmp_dir: Path,
        dev: torch.device,
        n_parts_hashed: int = 32,
        n_parts_direct: int = 16,
    ) -> None:
        self.tmp_dir = tmp_dir
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.dev = dev
        self.n_parts_hashed = n_parts_hashed
        self.n_parts_direct = n_parts_direct
        self.buf_k: dict[str, list[np.ndarray]] = defaultdict(list)
        self.buf_t: dict[str, list[np.ndarray]] = defaultdict(list)
        self.buf_c: dict[str, list[np.ndarray]] = defaultdict(list)
        self.buf_rows: dict[str, int] = defaultdict(int)

    def _n_parts(self, chan: str) -> int:
        return self.n_parts_direct if chan in ("ng2", "syn3") else self.n_parts_hashed

    def _dedup_arrs(
        self,
        k: np.ndarray,
        t: np.ndarray,
        c: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if k.size == 0:
            return k, t, c
        if self.dev.type == "cuda" and k.size <= 35_000_000:
            k_t = torch.from_numpy(np.ascontiguousarray(k).view(np.int64)).to(self.dev)
            t_t = torch.from_numpy(np.ascontiguousarray(t).astype(np.int64)).to(self.dev)
            c_t = torch.from_numpy(np.ascontiguousarray(c).astype(np.int64)).to(self.dev)
            uk_g, ut_g, uc_g = _dedup_pairs_gpu_weighted(k_t, t_t, c_t)
            return (
                uk_g.cpu().numpy().view(np.uint64),
                ut_g.cpu().numpy().astype(np.int16),
                uc_g.cpu().numpy().astype(np.uint32),
            )
        return _dedup_pairs_np(k, t, c)

    def add(self, chan: str, k: np.ndarray, t: np.ndarray, c: np.ndarray) -> None:
        if k.size == 0:
            return
        self.buf_k[chan].append(k)
        self.buf_t[chan].append(t)
        self.buf_c[chan].append(c)
        self.buf_rows[chan] += int(k.size)
        if self.buf_rows[chan] >= SHARD_FLUSH_ROWS:
            self.flush(chan)

    def flush(self, chan: str) -> None:
        if self.buf_rows[chan] == 0:
            return
        k = np.concatenate(self.buf_k[chan])
        t = np.concatenate(self.buf_t[chan])
        c = np.concatenate(self.buf_c[chan])
        self.buf_k[chan].clear()
        self.buf_t[chan].clear()
        self.buf_c[chan].clear()
        self.buf_rows[chan] = 0

        uk, ut, uc = self._dedup_arrs(k, t, c)
        del k, t, c
        if uk.size == 0:
            return

        n_parts = self._n_parts(chan)
        mask = np.uint64(n_parts - 1)
        if chan in ("ng2", "syn3"):
            parts = (uk & mask).astype(np.int32)
        else:
            parts = ((uk >> np.uint64(24)) & mask).astype(np.int32)

        order = np.argsort(parts, kind="mergesort")
        parts_s = parts[order]
        rec = np.empty(uk.size, dtype=DTYPE_REC)
        rec["k"] = uk[order]
        rec["t"] = ut[order]
        rec["c"] = uc[order]
        del uk, ut, uc, order, parts

        counts_p = np.bincount(parts_s, minlength=n_parts)
        off = 0
        for p in range(n_parts):
            cnt_p = int(counts_p[p])
            if cnt_p > 0:
                with open(self.tmp_dir / f"{chan}_p{p:02d}.bin", "ab") as f:
                    rec[off : off + cnt_p].tofile(f)
                off += cnt_p

    def iter_partitions(
        self,
        chan: str,
        cms_offset: int,
        min_cnt: int,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Yield deduplicated, threshold-filtered ``(uk, ut, uc)`` partition by partition."""
        self.flush(chan)
        n_parts = self._n_parts(chan)
        for p in range(n_parts):
            bin_p = self.tmp_dir / f"{chan}_p{p:02d}.bin"
            if not bin_p.exists():
                continue
            rec = np.fromfile(bin_p, dtype=DTYPE_REC)
            bin_p.unlink(missing_ok=True)
            if rec.size == 0:
                continue
            k = np.ascontiguousarray(rec["k"])
            t = np.ascontiguousarray(rec["t"])
            c = np.ascontiguousarray(rec["c"])
            del rec

            uk, ut, uc = self._dedup_arrs(k, t, c)
            del k, t, c
            if cms_offset > 0:
                uc = uc + np.uint32(cms_offset)
            keep = uc >= min_cnt
            if np.any(keep):
                yield uk[keep], ut[keep], uc[keep]
            del uk, ut, uc


def _fill_direct_rows(
    cnt_arr: np.ndarray,
    tok_arr: np.ndarray,
    val_arr: np.ndarray,
    uk: np.ndarray,
    ut: np.ndarray,
    uc: np.ndarray,
    n_slots: int,
    k_width: int,
) -> None:
    """Fill disjoint direct-table contexts from a partition into ``(cnt_arr, tok_arr, val_arr)``."""
    if uk.size == 0:
        return
    order = np.lexsort((-uc.astype(np.int64), uk))
    k = uk[order].astype(np.int64)
    t = ut[order]
    c = uc[order].astype(np.float64)

    is_new = np.empty(k.size, dtype=bool)
    is_new[0] = True
    is_new[1:] = k[1:] != k[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = k.size
    grp_tot = np.add.reduceat(c, starts)
    grp_ctx = k[starts]

    lens = ends - starts
    grp_ids = np.repeat(np.arange(starts.size, dtype=np.int64), lens)
    ranks = np.arange(k.size, dtype=np.int64) - np.repeat(starts, lens)
    keep = (ranks < k_width) & (k >= 0) & (k < n_slots)

    sub_ctx = k[keep]
    sub_rk = ranks[keep]
    sub_grp = grp_ids[keep]
    probs = c[keep] / (grp_tot[sub_grp] + 2.0)

    valid_g = (grp_ctx >= 0) & (grp_ctx < n_slots)
    cnt_arr[grp_ctx[valid_g]] = encode_count_u8_np(grp_tot[valid_g])
    tok_arr[sub_ctx, sub_rk] = t[keep]
    val_arr[sub_ctx, sub_rk] = encode_prob_u8_np(probs)


def _reduce_partition_to_buckets(
    uk: np.ndarray,
    ut: np.ndarray,
    uc: np.ndarray,
    k_width: int,
    max_groups_part: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Group one partition's ``(ctx_hash, tok, cnt)`` into top ``max_groups_part`` compact buckets."""
    if uk.size == 0 or max_groups_part <= 0:
        return (
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.float64),
            np.empty((0, k_width), dtype=np.int16),
            np.empty((0, k_width), dtype=np.uint8),
        )

    order = np.lexsort((-uc.astype(np.int64), uk))
    k = uk[order]
    t = ut[order]
    c = uc[order].astype(np.float64)

    is_new = np.empty(k.size, dtype=bool)
    is_new[0] = True
    is_new[1:] = k[1:] != k[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = k.size
    grp_tot = np.add.reduceat(c, starts)
    u_hashes = k[starts]

    if starts.size > max_groups_part:
        top_grp_order = np.argpartition(-grp_tot, max_groups_part - 1)[:max_groups_part]
    else:
        top_grp_order = np.arange(starts.size, dtype=np.int64)
    g_keep = top_grp_order.size

    grp_remap = np.full(starts.size, -1, dtype=np.int64)
    grp_remap[top_grp_order] = np.arange(g_keep, dtype=np.int64)

    lens = ends - starts
    grp_ids = np.repeat(np.arange(starts.size, dtype=np.int64), lens)
    ranks = np.arange(k.size, dtype=np.int64) - np.repeat(starts, lens)
    mapped = grp_remap[grp_ids]
    keep = (mapped >= 0) & (ranks < k_width)

    out_tok = np.full((g_keep, k_width), -1, dtype=np.int16)
    out_val = np.zeros((g_keep, k_width), dtype=np.uint8)
    s_m = mapped[keep]
    s_r = ranks[keep]
    probs = c[keep] / (grp_tot[grp_ids[keep]] + 2.0)
    out_tok[s_m, s_r] = t[keep]
    out_val[s_m, s_r] = encode_prob_u8_np(probs)
    return u_hashes[top_grp_order], grp_tot[top_grp_order], out_tok, out_val


def _insert_reduced_partitions(
    tbl_tag: np.ndarray,
    tbl_cnt: np.ndarray,
    tbl_tok: np.ndarray,
    tbl_val: np.ndarray,
    part_results: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    max_fill_ratio: float = 0.65,
) -> tuple[int, int]:
    """Merge reduced per-partition buckets, keep global top ``0.65*M``, and bulk probe-insert."""
    if not part_results:
        return 0, 0
    h_all = np.concatenate([r[0] for r in part_results])
    g_all = np.concatenate([r[1] for r in part_results])
    t_all = np.concatenate([r[2] for r in part_results], axis=0)
    v_all = np.concatenate([r[3] for r in part_results], axis=0)
    del part_results
    if h_all.size == 0:
        return 0, 0

    m_cap = int(tbl_cnt.shape[0])
    max_groups = int(max_fill_ratio * m_cap)
    top_order = np.argsort(-g_all)[:max_groups]
    return probe_insert_unique_np(
        tbl_tag,
        tbl_cnt,
        tbl_tok,
        tbl_val,
        h_all[top_order],
        encode_count_u8_np(g_all[top_order]),
        t_all[top_order],
        v_all[top_order],
        n_probes=8,
    )


def compile_corpus_tables(
    bank: SparseTableBankFW,
    tokenizer: Tokenizer,
    train_start_raw_idx: int,
    compile_tokens: int,
    tmp_dir: Path,
    dev: torch.device,
) -> tuple[int, int]:
    """Stream FineWeb-Edu tokens cleanly after splits and populate corpus tables."""
    t0 = time.perf_counter()
    print(f"[compile] streaming {compile_tokens/1e9:.2f}B train tokens onto {dev} CMS ...", flush=True)

    # Async batch tokenization queue keeps HF streaming + BPE Rust fast in background.
    batch_q: queue.Queue[tuple[torch.Tensor, int, int] | None] = queue.Queue(maxsize=4)

    def _producer() -> None:
        buf: list[str] = []
        tot_tok = 0
        last_raw = train_start_raw_idx
        for raw_idx, txt in _iter_fineweb_eligible(train_start_raw_idx):
            buf.append(txt)
            last_raw = raw_idx
            if len(buf) >= 2048:
                encs = tokenizer.encode_batch(buf)
                buf.clear()
                flat: list[int] = []
                n_tok = 0
                for enc in encs:
                    if enc.ids:
                        flat.append(0)
                        flat.extend(enc.ids)
                        n_tok += len(enc.ids) + 1
                tot_tok += n_tok
                batch_q.put((torch.tensor(flat, dtype=torch.int32), n_tok, last_raw + 1))
                if tot_tok >= compile_tokens:
                    break
        if buf and tot_tok < compile_tokens:
            encs = tokenizer.encode_batch(buf)
            flat = []
            n_tok = 0
            for enc in encs:
                if enc.ids:
                    flat.append(0)
                    flat.extend(enc.ids)
                    n_tok += len(enc.ids) + 1
            tot_tok += n_tok
            batch_q.put((torch.tensor(flat, dtype=torch.int32), n_tok, last_raw + 1))
        batch_q.put(None)

    prod_th = threading.Thread(target=_producer, daemon=True)
    prod_th.start()

    syn_map_gpu = bank.syn_of_tok.to(device=dev, dtype=torch.int64)
    con_map_gpu = bank.concept_of_tok.to(device=dev, dtype=torch.int64)
    bloom = _BloomCascadeGPU(dev)
    collector = _PartitionedShardCollector(tmp_dir, dev)

    seen_tokens = 0
    post_compile_raw_idx = train_start_raw_idx
    batch_idx = 0

    def _to_host(u_k: torch.Tensor, u_n: torch.Tensor, u_c: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            u_k.cpu().numpy().view(np.uint64),
            u_n.cpu().numpy().astype(np.int16),
            u_c.cpu().numpy().astype(np.uint32),
        )

    def _collect_hashed(ch: str, hashes_i64: torch.Tensor, nxt_i64: torch.Tensor, valid: torch.Tensor) -> None:
        if not bool(valid.any()):
            return
        uk_g, ut_g, uc_g = _dedup_pairs_gpu(hashes_i64[valid], nxt_i64[valid])
        keep = bloom.filter_and_update(_CHAN_SEED[ch], uk_g, ut_g, uc_g)
        if bool(keep.any()):
            collector.add(ch, *_to_host(uk_g[keep], ut_g[keep], uc_g[keep]))

    while True:
        item = batch_q.get()
        if item is None:
            break
        flat_cpu, n_tok, next_raw = item
        seen_tokens += n_tok
        post_compile_raw_idx = next_raw
        batch_idx += 1

        arr = flat_cpu.to(device=dev, dtype=torch.int64)
        n = arr.shape[0]
        if n < 10:
            continue

        eos = arr == 0
        syns = syn_map_gpu[arr]
        cons = con_map_gpu[arr]

        # Targets are shifted positions t + 1 cleanly within the same document (arr[t+1] != 0).
        x_end = arr[:-1]
        y_nxt = arr[1:]
        not_eos = ~eos
        ok1 = not_eos[1:]  # valid target (may start doc when x_end == 0 for ng2)
        ok_body = not_eos[:-1] & not_eos[1:]  # both t and t+1 in same doc

        # ng2 & syn3 direct channels (no Bloom filter needed).
        if bool(ok1.any()):
            collector.add("ng2", *_to_host(*_dedup_pairs_gpu(x_end[ok1], y_nxt[ok1])))

        # Build cumulative shifted non-eos valid masks strictly without crossing <|eos|>.
        m2 = ok_body[1:] & not_eos[:-2]
        m3 = m2[1:] & not_eos[:-3]
        m4 = m3[1:] & not_eos[:-4]
        m5 = m4[1:] & not_eos[:-5]

        # syn3 [syn_{t-1}, syn_t -> tok_{t+1}]
        if bool(m2.any()):
            s_key = syns[:-2] * bank.cfg.syn_size + syns[1:-1]
            collector.add("syn3", *_to_host(*_dedup_pairs_gpu(s_key[m2], arr[2:][m2])))

        # Hashed n-grams
        _collect_hashed("ng3", hash_pack4_pt(CHAN_NG3, arr[:-2], arr[1:-1]), arr[2:], m2)
        _collect_hashed("ng4", hash_pack4_pt(CHAN_NG4, arr[:-3], arr[1:-2], arr[2:-1]), arr[3:], m3)
        _collect_hashed("ng5", hash_pack4_pt(CHAN_NG5, arr[:-4], arr[1:-3], arr[2:-2], arr[3:-1]), arr[4:], m4)
        _collect_hashed(
            "ng6", hash_ng6_pt(arr[:-5], arr[1:-4], arr[2:-3], arr[3:-2], arr[4:-1]), arr[5:], m5
        )

        # Hashed skip-grams & syn4
        _collect_hashed("skip2", hash_pack4_pt(CHAN_SKIP2, arr[:-3], arr[2:-1]), arr[3:], m3)
        _collect_hashed("skip3", hash_pack4_pt(CHAN_SKIP3, arr[:-4], arr[3:-1]), arr[4:], m4)
        _collect_hashed("skip_tri", hash_pack4_pt(CHAN_SKIP_TRI, arr[:-4], arr[2:-2]), arr[4:], m4)
        _collect_hashed("syn4", hash_pack4_pt(CHAN_SYN4, syns[:-3], syns[1:-2], syns[2:-1]), arr[3:], m3)

        # Concept pairs batched across offsets d in (1, 2, 4, 8) cleanly within same document.
        doc_id = torch.cumsum(eos.to(torch.int32), dim=0)
        cp_hashes, cp_nxts = [], []
        for d in (1, 2, 4, 8):
            if n <= d + 1:
                continue
            ok_cp = (
                not_eos[: -(d + 1)]
                & not_eos[d:-1]
                & not_eos[d + 1 :]
                & (doc_id[: -(d + 1)] == doc_id[d + 1 :])
            )
            if bool(ok_cp.any()):
                cp_hashes.append(hash_pack4_pt(CHAN_CONCEPT_PAIR, cons[: -(d + 1)][ok_cp], cons[d:-1][ok_cp]))
                cp_nxts.append(arr[d + 1 :][ok_cp])
        if cp_hashes:
            all_ch = torch.cat(cp_hashes)
            all_cy = torch.cat(cp_nxts)
            uk_g, ut_g, uc_g = _dedup_pairs_gpu(all_ch, all_cy)
            keep = bloom.filter_and_update(_CHAN_SEED["concept_pair"], uk_g, ut_g, uc_g)
            if bool(keep.any()):
                collector.add("concept_pair", *_to_host(uk_g[keep], ut_g[keep], uc_g[keep]))

        if batch_idx % 25 == 0 or seen_tokens >= compile_tokens:
            dt = max(1e-3, time.perf_counter() - t0)
            print(
                f"[compile] {seen_tokens/1e6:7.1f}M / {compile_tokens/1e6:.0f}M tok "
                f"({seen_tokens/dt/1e6:.2f}M tok/s, elapsed={dt:.0f}s)",
                flush=True,
            )

    prod_th.join(timeout=10.0)
    # Free GPU Bloom VRAM before CPU merge & probe insertion.
    del bloom, syn_map_gpu, con_map_gpu
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    print("[compile] finalizing 32-way partitioned shards -> compact tables ...", flush=True)
    k_attr_map = {n: k for n, _, k in HASHED_TABLE_SPECS}
    for ch in ALL_CORPUS_CHANS:
        t_ch = time.perf_counter()
        is_hashed = ch in CORPUS_HASHED_CHANS
        cms_off = 2 if is_hashed else 0
        min_cnt = 3 if is_hashed else 2
        if ch == "ng2":
            n_slots, kw = bank.cfg.vocab_size, bank.cfg.k_ng2
            c_a = np.zeros(n_slots, dtype=np.uint8)
            t_a = np.full((n_slots, kw), -1, dtype=np.int16)
            v_a = np.zeros((n_slots, kw), dtype=np.uint8)
            for uk, ut, uc in collector.iter_partitions(ch, cms_offset=cms_off, min_cnt=min_cnt):
                _fill_direct_rows(c_a, t_a, v_a, uk, ut, uc, n_slots, kw)
            bank.ng2_cnt.copy_(torch.from_numpy(c_a))
            bank.ng2_tok.copy_(torch.from_numpy(t_a))
            bank.ng2_val.copy_(torch.from_numpy(v_a))
            print(f"[compile]   ng2 finalized ({time.perf_counter()-t_ch:.1f}s): occ={int((c_a>0).sum()):,} nz={int((t_a>=0).sum()):,}", flush=True)
        elif ch == "syn3":
            n_slots, kw = bank.cfg.syn_size * bank.cfg.syn_size, bank.cfg.k_syn3
            c_a = np.zeros(n_slots, dtype=np.uint8)
            t_a = np.full((n_slots, kw), -1, dtype=np.int16)
            v_a = np.zeros((n_slots, kw), dtype=np.uint8)
            for uk, ut, uc in collector.iter_partitions(ch, cms_offset=cms_off, min_cnt=min_cnt):
                _fill_direct_rows(c_a, t_a, v_a, uk, ut, uc, n_slots, kw)
            bank.syn3_cnt.copy_(torch.from_numpy(c_a))
            bank.syn3_tok.copy_(torch.from_numpy(t_a))
            bank.syn3_val.copy_(torch.from_numpy(v_a))
            print(f"[compile]   syn3 finalized ({time.perf_counter()-t_ch:.1f}s): occ={int((c_a>0).sum()):,} nz={int((t_a>=0).sum()):,}", flush=True)
        else:
            kw = int(getattr(bank.cfg, k_attr_map[ch]))
            tbl_cnt = getattr(bank, f"{ch}_cnt").numpy()
            max_part = math.ceil(0.75 * int(tbl_cnt.shape[0]) / collector.n_parts_hashed)
            part_res = [
                _reduce_partition_to_buckets(uk, ut, uc, kw, max_part)
                for uk, ut, uc in collector.iter_partitions(ch, cms_offset=cms_off, min_cnt=min_cnt)
            ]
            ins, drp = _insert_reduced_partitions(
                getattr(bank, f"{ch}_tag").numpy(),
                tbl_cnt,
                getattr(bank, f"{ch}_tok").numpy(),
                getattr(bank, f"{ch}_val").numpy(),
                part_res,
                max_fill_ratio=0.65,
            )
            print(f"[compile]   {ch:12s} ({time.perf_counter()-t_ch:.1f}s): inserted={ins:,} probe_drops={drp:,}", flush=True)
        gc.collect()

    return seen_tokens, post_compile_raw_idx


# ---------------------------------------------------------------------------
# Phase 0E: PureSparse 0-GD Evaluation
# ---------------------------------------------------------------------------

def eval_pure_sparse(
    bank: SparseTableBankFW,
    tokenizer: Tokenizer,
    docs: list[str],
    dev: torch.device,
    seq_len: int = 512,
    batch_size: int = 8,
    chunk_t: int = 64,
) -> dict[str, float | int]:
    """Evaluate 0-GD standalone PureSparse channel probabilities on exact held-out docs."""
    encode_fn = lambda s: tokenizer.encode(s).ids
    blocks, total_bytes, n_valid = pack_eval_blocks(docs, encode_fn, eos_id=0, seq_len=seq_len)
    blocks_t = torch.from_numpy(blocks)
    total_nll = 0.0
    t0 = time.perf_counter()

    with torch.no_grad():
        for i in range(0, blocks_t.shape[0], batch_size):
            batch = blocks_t[i : i + batch_size].to(dev)
            x = batch[:, :-1].to(torch.int64)
            y = batch[:, 1:].to(torch.int64)
            bsz, slen = x.shape
            all_toks, _, all_prbs, _ = bank.lookup_chunk(x, 0, slen)
            toks_3d = [t.view(bsz, slen, -1) for t in all_toks]
            prbs_3d = [p.view(bsz, slen, -1) for p in all_prbs]

            for s in range(0, slen, chunk_t):
                e = min(slen, s + chunk_t)
                n_pos = bsz * (e - s)
                ct_toks = [t[:, s:e, :].reshape(n_pos, -1) for t in toks_3d]
                ct_prbs = [p[:, s:e, :].reshape(n_pos, -1) for p in prbs_3d]
                probs = bank.pure_sparse_probs_chunk(ct_toks, ct_prbs)
                log_p = torch.log(probs.clamp(min=1e-9))
                y_c = y[:, s:e].reshape(-1)
                valid = y_c >= 0
                if bool(valid.any()):
                    nll_vec = -log_p[valid, y_c[valid]]
                    total_nll += float(nll_vec.sum().item())

    dt = max(1e-6, time.perf_counter() - t0)
    res = compute_bpb_metrics(total_nll, total_bytes, n_valid)
    res["eval_sec"] = round(dt, 2)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--tmp-dir", default="/tmp/wfw_shards")
    ap.add_argument("--compile-tokens", type=int, default=1_000_000_000)
    ap.add_argument("--val-docs", type=int, default=2000)
    ap.add_argument("--test-docs", type=int, default=2000)
    ap.add_argument("--bpe-docs", type=int, default=50000)
    ap.add_argument("--svd-docs", type=int, default=100000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ready-file", default="")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    tmp_dir = Path(args.tmp_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ready_p = Path(args.ready_file) if args.ready_file else None
    dev = _pick_device(args.device)

    # 0A & 0B
    bpe_txt, train_start_raw_idx = extract_splits(
        ckpt_dir, tmp_dir, args.val_docs, args.test_docs, args.bpe_docs, ready_p
    )
    tokenizer = train_bpe32k(bpe_txt, ckpt_dir, vocab_size=32768)

    # 0C
    cfg = TableConfig()
    svd_norm, rarity, syn_map, con_map, a_idx, a_val, emit_tok, emit_val = build_semantic_geometry(
        tokenizer, train_start_raw_idx, args.svd_docs, cfg, ckpt_dir, dev
    )

    bank = SparseTableBankFW(cfg)  # stays in CPU RAM while 1B shards finalize
    bank.tok_rarity.copy_(torch.from_numpy(rarity))
    bank.syn_of_tok.copy_(torch.from_numpy(syn_map))
    bank.concept_of_tok.copy_(torch.from_numpy(con_map))
    bank.concept_A_idx.copy_(torch.from_numpy(a_idx))
    bank.concept_A_val.copy_(torch.from_numpy(a_val))
    bank.concept_emit_tok.copy_(torch.from_numpy(emit_tok))
    bank.concept_emit_val.copy_(torch.from_numpy(emit_val))

    # 0D
    compiled_tokens, post_compile_raw_idx = compile_corpus_tables(
        bank, tokenizer, train_start_raw_idx, args.compile_tokens, tmp_dir, dev
    )

    # 0E: KB facts + tables_fw.pt + PureSparse 0-GD eval
    world_p, edits_p, _ = write_kb_files(ckpt_dir)
    world_lines = world_p.read_text(encoding="utf-8").splitlines()
    kb_rules = compile_kb_rules(
        world_lines,
        encode_fn=lambda s: tokenizer.encode(s).ids,
        concept_id_of_tok=con_map,
        tok_rarity=rarity,
        base_count=5000.0,
    )
    kb_res = bank.hot_swap_wsp(kb_rules, replace_existing=False)
    print(f"[prep] loaded {len(world_lines)} KB lines -> wsp entries={kb_res}", flush=True)

    tables_path = ckpt_dir / "tables_fw.pt"
    bank.save_tables(tables_path)
    stats = bank.table_stats()
    (out_dir / "table_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    split_meta = {
        "val_docs": args.val_docs,
        "test_docs": args.test_docs,
        "bpe_docs": args.bpe_docs,
        "svd_docs": args.svd_docs,
        "train_start_raw_idx": train_start_raw_idx,
        "compile_tokens": compiled_tokens,
        "post_compile_raw_idx": post_compile_raw_idx,
    }
    (ckpt_dir / "split_meta.json").write_text(json.dumps(split_meta, indent=2), encoding="utf-8")

    print("[prep] evaluating PureSparse 0-GD baseline on val & test ...", flush=True)
    bank_dev = bank.to(dev)
    val_docs = load_jsonl_docs(ckpt_dir / "val_docs.jsonl")
    test_docs = load_jsonl_docs(ckpt_dir / "test_docs.jsonl")
    ps_val = eval_pure_sparse(bank_dev, tokenizer, val_docs, dev)
    ps_test = eval_pure_sparse(bank_dev, tokenizer, test_docs, dev)
    ps_out = {"val": ps_val, "test": ps_test, "compiled_tokens": compiled_tokens}
    (out_dir / "pure_sparse_eval.json").write_text(json.dumps(ps_out, indent=2), encoding="utf-8")
    print(
        f"[prep] PureSparse 0-GD: val_bpb={ps_val['bpb']:.4f} val_ppl={ps_val['tok_ppl']:.2f} | "
        f"test_bpb={ps_test['bpb']:.4f} | total_nz={stats['_total']['nonzero_entries']:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
