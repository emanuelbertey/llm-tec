"""Shared dataset-split loading, exact byte-parity packing, and prompt utilities."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

import numpy as np


GEN_PROMPTS: tuple[str, ...] = (
    "Photosynthesis is the biological process by which",
    "In computer science, a hash table achieves constant average lookup time by",
    "The laws of thermodynamics govern how energy is transferred between",
    "During the Industrial Revolution in eighteenth-century Europe,",
    "To prove the Pythagorean theorem for a right triangle,",
    "When water freezes at zero degrees Celsius under standard atmospheric pressure,",
)


def load_jsonl_docs(path: str | Path) -> list[str]:
    """Load raw document text strings from a JSONL file."""
    docs: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line)["text"])
    return docs


def pack_eval_blocks(
    docs: list[str],
    encode_fn: Callable[[str], list[int]],
    eos_id: int,
    seq_len: int = 512,
) -> tuple[np.ndarray, int, int]:
    """Pack raw documents as ``[eos] + doc_0 + [eos] + doc_1 + ... + [eos]`` into ``[N, seq_len + 1]``.

    Returns ``(blocks_i32, total_utf8_bytes, total_valid_targets)``.
    Padding positions at the tail of the final block use ``-1``.
    """
    total_bytes = sum(len(d.encode("utf-8")) for d in docs)
    stream: list[int] = [int(eos_id)]
    for d in docs:
        ids = encode_fn(d)
        if not ids:
            continue
        stream.extend(ids)
        stream.append(int(eos_id))

    if len(stream) < 2:
        raise ValueError("Document stream too short for evaluation.")

    # Slice stride-seq_len overlapping +1 target windows so every single transition y_t is scored once.
    n_trans = len(stream) - 1
    n_blocks = (n_trans + seq_len - 1) // seq_len
    padded_len = n_blocks * seq_len + 1
    arr = np.full((padded_len,), -1, dtype=np.int32)
    arr[: len(stream)] = np.asarray(stream, dtype=np.int32)

    blocks = np.full((n_blocks, seq_len + 1), -1, dtype=np.int32)
    for b in range(n_blocks):
        s = b * seq_len
        blocks[b] = arr[s : s + seq_len + 1]
    return blocks, total_bytes, n_trans


def compute_bpb_metrics(
    total_nll_nats: float,
    total_bytes: int,
    total_tokens: int,
    qwen_eval_tokens: int | None = None,
) -> dict[str, float | int]:
    """Compute exact Bits-Per-Byte, native-token PPL, and optional Qwen-equivalent PPL."""
    bpb = total_nll_nats / max(1.0, float(total_bytes) * math.log(2.0))
    tok_ppl = math.exp(min(30.0, total_nll_nats / max(1, total_tokens)))
    out: dict[str, float | int] = {
        "total_bytes": int(total_bytes),
        "total_tokens": int(total_tokens),
        "total_nll_nats": float(total_nll_nats),
        "bpb": float(bpb),
        "tok_ppl": float(tok_ppl),
    }
    if qwen_eval_tokens is not None and qwen_eval_tokens > 0:
        out["qwen_equiv_ppl"] = float(math.exp(min(30.0, total_nll_nats / qwen_eval_tokens)))
    return out


def find_artifact(filename: str, roots: list[Path]) -> Path:
    """Locate ``filename`` cleanly across local dirs or mounted ``/kaggle/input`` trees."""
    for root in roots:
        if not root.exists():
            continue
        direct = root / filename
        if direct.exists():
            return direct
        matches = sorted(root.rglob(filename))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not find {filename} under {[str(r) for r in roots]}")
