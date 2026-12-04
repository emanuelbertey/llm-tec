"""Exact 64-bit SplitMix hashing and compact storage codecs shared between
NumPy (table compiler) and PyTorch CPU/CUDA (lookup engine).

All hash keys use unsigned 64-bit arithmetic semantics emulated bit-for-bit
on signed PyTorch ``int64`` tensors so CPU/GPU tables compiled in NumPy give
identical hashes and 32-bit tags during PyTorch inference/training.
"""

from __future__ import annotations

import math
import struct
from typing import Sequence

import numpy as np
import torch


def _u64_to_i64(u: int) -> int:
    """Convert unsigned 64-bit integer to exact two's complement signed int64."""
    return struct.unpack("q", struct.pack("Q", u & 0xFFFFFFFFFFFFFFFF))[0]


# SplitMix64 constants (uint64 and signed int64 two's complement equivalents).
U64_MASK = 0xFFFFFFFFFFFFFFFF
_SM_ADD_U = 0x9E3779B97F4A7C15
_SM_MUL1_U = 0xBF58476D1CE4E5B9
_SM_MUL2_U = 0x94D049BB133111EB

_SM_ADD_I = _u64_to_i64(_SM_ADD_U)
_SM_MUL1_I = _u64_to_i64(_SM_MUL1_U)
_SM_MUL2_I = _u64_to_i64(_SM_MUL2_U)

_MASK34_I = (1 << 34) - 1  # mask after >> 30
_MASK37_I = (1 << 37) - 1  # mask after >> 27
_MASK33_I = (1 << 33) - 1  # mask after >> 31

# Domain-separation channel IDs (distinct odd salts).
CHAN_NG3 = 1
CHAN_NG4 = 2
CHAN_NG5 = 3
CHAN_NG6 = 4
CHAN_SKIP2 = 5
CHAN_SKIP3 = 6
CHAN_SKIP_TRI = 7
CHAN_SYN4 = 8
CHAN_CONCEPT_PAIR = 9
CHAN_WSP_PHRASE = 10
CHAN_WSP_FACT = 11

# Position salts for variable-length / >4-token hash chains.
POS_SALTS_U = (
    0x243F6A8885A308D3,
    0x13198A2E03707344,
    0xA4093822299F31D0,
    0x082EFA98EC4E6C89,
    0x452821E638D01377,
    0xBE5466CF34E90C6C,
    0xC0AC29B7C97C50DD,
    0x3F84D5B5B5470917,
)
POS_SALTS_I = tuple(_u64_to_i64(u) for u in POS_SALTS_U)

# Count-quantization scale: cnt=1 -> 10, cnt=1e8 -> ~253, 0 = empty sentinel.
CNT_LOG_SCALE = 13.7


# ---------------------------------------------------------------------------
# SplitMix64 core (exact NumPy <-> PyTorch parity)
# ---------------------------------------------------------------------------

def splitmix64_np(x: np.ndarray) -> np.ndarray:
    """Vectorized 64-bit SplitMix finalizer over uint64 array."""
    with np.errstate(over="ignore"):
        z = np.asarray(x, dtype=np.uint64) + np.uint64(_SM_ADD_U)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(_SM_MUL1_U)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(_SM_MUL2_U)
        z = z ^ (z >> np.uint64(31))
    return z


def splitmix64_pt(x: torch.Tensor) -> torch.Tensor:
    """Vectorized 64-bit SplitMix finalizer over PyTorch int64 CPU/CUDA tensor."""
    z = x + _SM_ADD_I
    z = (z ^ ((z >> 30) & _MASK34_I)) * _SM_MUL1_I
    z = (z ^ ((z >> 27) & _MASK37_I)) * _SM_MUL2_I
    z = z ^ ((z >> 31) & _MASK33_I)
    return z


def extract_tag_np(h: np.ndarray) -> np.ndarray:
    """Extract upper 32 bits of uint64 hash as signed int32."""
    return (h >> np.uint64(32)).astype(np.uint32).view(np.int32)


def extract_tag_pt(h: torch.Tensor) -> torch.Tensor:
    """Extract upper 32 bits of int64 hash as signed int32."""
    return (h >> 32).to(torch.int32)


# ---------------------------------------------------------------------------
# Compact uint8 codecs for counts and probabilities
# ---------------------------------------------------------------------------

def encode_count_u8_np(cnt: np.ndarray) -> np.ndarray:
    """Encode positive integer/float counts >= 1 into uint8 [1..255] (0=empty)."""
    q = np.rint(CNT_LOG_SCALE * np.log1p(np.maximum(cnt.astype(np.float64), 0.0)))
    q = np.clip(q, 1.0, 255.0).astype(np.uint8)
    return q


def encode_count_u8_scalar(cnt: float) -> int:
    """Scalar version of encode_count_u8_np for Python KB builders."""
    q = round(CNT_LOG_SCALE * math.log1p(max(float(cnt), 0.0)))
    return max(1, min(255, int(q)))


def decode_count_log1p_pt(cnt_q: torch.Tensor) -> torch.Tensor:
    """Decode uint8 cnt_q -> float32 approximate log1p(count)."""
    return cnt_q.to(torch.float32) * (1.0 / CNT_LOG_SCALE)


def encode_prob_u8_np(prob: np.ndarray) -> np.ndarray:
    """Encode smoothed probability p in [0, 1] into uint8 via round(255 * sqrt(p))."""
    p = np.clip(prob.astype(np.float64), 0.0, 1.0)
    q = np.rint(255.0 * np.sqrt(p))
    # Ensure genuinely non-zero probs keep >= 1 unless literally 0.
    q = np.where((p > 0.0) & (q < 1.0), 1.0, q)
    return np.clip(q, 0.0, 255.0).astype(np.uint8)


def encode_prob_u8_scalar(prob: float) -> int:
    """Scalar version of encode_prob_u8_np."""
    p = max(0.0, min(1.0, float(prob)))
    q = round(255.0 * math.sqrt(p))
    if p > 0.0 and q < 1:
        q = 1
    return max(0, min(255, int(q)))


def decode_sqrt_prob_pt(val_q: torch.Tensor) -> torch.Tensor:
    """Decode uint8 val_q -> float32 sqrt(prob) in [0, 1]."""
    return val_q.to(torch.float32) * (1.0 / 255.0)


# ---------------------------------------------------------------------------
# Bijective <=4-token packers and >4-token / variable-length hash mixers
# ---------------------------------------------------------------------------

def hash_pack4_np(
    chan_id: int,
    a: np.ndarray,
    b: np.ndarray | int = 0,
    c: np.ndarray | int = 0,
    d: np.ndarray | int = 0,
) -> np.ndarray:
    """Hash up to 4 non-negative 15-bit IDs (0..32767) with exact channel tag."""
    key = (
        (np.uint64(chan_id) << np.uint64(60))
        | ((np.asarray(a, dtype=np.uint64) & np.uint64(0x7FFF)) << np.uint64(45))
        | ((np.asarray(b, dtype=np.uint64) & np.uint64(0x7FFF)) << np.uint64(30))
        | ((np.asarray(c, dtype=np.uint64) & np.uint64(0x7FFF)) << np.uint64(15))
        | (np.asarray(d, dtype=np.uint64) & np.uint64(0x7FFF))
    )
    return splitmix64_np(key)


def hash_pack4_pt(
    chan_id: int,
    a: torch.Tensor,
    b: torch.Tensor | int = 0,
    c: torch.Tensor | int = 0,
    d: torch.Tensor | int = 0,
) -> torch.Tensor:
    """PyTorch exact equivalent of hash_pack4_np."""
    chan_mask = _u64_to_i64((int(chan_id) & 0xF) << 60)
    key = ((a.to(torch.int64) & 0x7FFF) << 45) | chan_mask
    if isinstance(b, torch.Tensor) or b != 0:
        bv = b.to(torch.int64) if isinstance(b, torch.Tensor) else int(b)
        key = key | ((bv & 0x7FFF) << 30)
    if isinstance(c, torch.Tensor) or c != 0:
        cv = c.to(torch.int64) if isinstance(c, torch.Tensor) else int(c)
        key = key | ((cv & 0x7FFF) << 15)
    if isinstance(d, torch.Tensor) or d != 0:
        dv = d.to(torch.int64) if isinstance(d, torch.Tensor) else int(d)
        key = key | (dv & 0x7FFF)
    return splitmix64_pt(key)


def hash_ng6_np(
    t_m5: np.ndarray,
    t_m4: np.ndarray,
    t_m3: np.ndarray,
    t_m2: np.ndarray,
    t_m1: np.ndarray,
) -> np.ndarray:
    """2-round hash for 5 context tokens of 6-gram."""
    h0 = hash_pack4_np(CHAN_NG6, t_m5, t_m4, t_m3, 0)
    tail = (
        ((np.asarray(t_m2, dtype=np.uint64) & np.uint64(0x7FFF)) << np.uint64(15))
        | (np.asarray(t_m1, dtype=np.uint64) & np.uint64(0x7FFF))
    ) ^ np.uint64(POS_SALTS_U[0])
    return splitmix64_np(h0 ^ tail)


def hash_ng6_pt(
    t_m5: torch.Tensor,
    t_m4: torch.Tensor,
    t_m3: torch.Tensor,
    t_m2: torch.Tensor,
    t_m1: torch.Tensor,
) -> torch.Tensor:
    """PyTorch exact equivalent of hash_ng6_np."""
    h0 = hash_pack4_pt(CHAN_NG6, t_m5, t_m4, t_m3, 0)
    tail = (
        ((t_m2.to(torch.int64) & 0x7FFF) << 15)
        | (t_m1.to(torch.int64) & 0x7FFF)
    ) ^ POS_SALTS_I[0]
    return splitmix64_pt(h0 ^ tail)


def hash_seq_np(chan_id: int, tokens_2d: np.ndarray) -> np.ndarray:
    """Hash a fixed-length sequence [N, L] (1 <= L <= 8) with length prefix."""
    n, seq_len = tokens_2d.shape
    seed = (np.uint64(chan_id) << np.uint64(56)) ^ np.uint64(seq_len)
    h = splitmix64_np(np.full(n, seed, dtype=np.uint64))
    for i in range(seq_len):
        salt = np.uint64(POS_SALTS_U[i % len(POS_SALTS_U)])
        ti = tokens_2d[:, i].astype(np.uint64, copy=False) & np.uint64(0x7FFF)
        h = splitmix64_np(h ^ (ti + salt))
    return h


def hash_seq_pt(chan_id: int, tokens_nd: torch.Tensor) -> torch.Tensor:
    """PyTorch exact equivalent of hash_seq_np for shape [..., L]."""
    seq_len = tokens_nd.shape[-1]
    seed = _u64_to_i64(((chan_id & 0xFF) << 56) ^ seq_len)
    h = torch.full(tokens_nd.shape[:-1], seed, dtype=torch.int64, device=tokens_nd.device)
    h = splitmix64_pt(h)
    for i in range(seq_len):
        salt = POS_SALTS_I[i % len(POS_SALTS_I)]
        ti = tokens_nd[..., i].to(torch.int64) & 0x7FFF
        h = splitmix64_pt(h ^ (ti + salt))
    return h


def hash_seq_list_scalar(chan_id: int, seq: Sequence[int]) -> int:
    """Hash a single Python list of token IDs matching hash_seq_np."""
    arr = np.asarray(seq, dtype=np.int64)[None, :]
    return int(hash_seq_np(chan_id, arr)[0])


def pack_u64_split(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (hash_uint64, tag_int32) helper."""
    return h, extract_tag_np(h)


def probe_insert_unique_np(
    tbl_tag: np.ndarray,
    tbl_cnt: np.ndarray,
    tbl_tok: np.ndarray,
    tbl_val: np.ndarray,
    hashes_u64: np.ndarray,
    cnt_q: np.ndarray,
    toks_i16: np.ndarray,
    vals_u8: np.ndarray,
    n_probes: int = 8,
) -> tuple[int, int]:
    """Vectorized batch insert of deduplicated keys using N-way linear probing.

    Expects ``hashes_u64`` to correspond to distinct context keys sorted in
    descending priority (higher-count / more valuable keys first) so any
    probe-table overflow beyond ``n_probes`` drops only tail entries.
    Returns ``(inserted_count, dropped_count)``.
    """
    n = int(hashes_u64.shape[0])
    if n == 0:
        return 0, 0
    mask = np.uint64(tbl_cnt.shape[0] - 1)
    tags = extract_tag_np(hashes_u64)
    placed = np.zeros(n, dtype=bool)
    inserted = 0

    for step in range(n_probes):
        rem = np.flatnonzero(~placed)
        if rem.size == 0:
            break
        slots = ((hashes_u64[rem] + np.uint64(step)) & mask).astype(np.int64)
        free = tbl_cnt[slots] == 0
        if not np.any(free):
            continue
        cand_idx = rem[free]
        cand_slots = slots[free]
        # Keep first (highest-priority) claimant for each empty slot.
        _, first_pos = np.unique(cand_slots, return_index=True)
        win_idx = cand_idx[first_pos]
        win_slots = cand_slots[first_pos]

        tbl_tag[win_slots] = tags[win_idx]
        tbl_cnt[win_slots] = cnt_q[win_idx]
        tbl_tok[win_slots] = toks_i16[win_idx]
        tbl_val[win_slots] = vals_u8[win_idx]
        placed[win_idx] = True
        inserted += int(win_idx.size)

    dropped = n - inserted
    return inserted, dropped

