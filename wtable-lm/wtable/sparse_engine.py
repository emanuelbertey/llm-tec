"""18-channel Sparse + Dynamic + WSP table lookup & hot-swap engine.

Designed for 16 GB T4 GPUs (compact int32 tags + uint8 counts/probs + int16 token IDs),
zero CPU-GPU syncs (no ``.nonzero()``), strict causality and ``<|eos|>`` document
isolation, exact incremental == chunked parity, and live WSP rule hot-swapping.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    CHAN_WSP_FACT,
    CHAN_WSP_PHRASE,
    decode_count_log1p_pt,
    decode_sqrt_prob_pt,
    encode_count_u8_np,
    encode_prob_u8_np,
    extract_tag_pt,
    hash_ng6_pt,
    hash_pack4_pt,
    hash_seq_pt,
)
from kb_fw import CompiledRule


CHANNEL_NAMES: tuple[str, ...] = (
    "ng2",
    "ng3",
    "ng4",
    "ng5",
    "ng6",
    "skip2",
    "skip3",
    "skip_tri",
    "syn3",
    "syn4",
    "concept_A",
    "concept_pair",
    "wsp_phrase",
    "wsp_fact",
    "dyn_ind2",
    "dyn_ind3",
    "dyn_cache",
    "dyn_rep",
)
NUM_CHANNELS = len(CHANNEL_NAMES)
IDX_NG2 = CHANNEL_NAMES.index("ng2")
IDX_NG3 = CHANNEL_NAMES.index("ng3")
IDX_NG4 = CHANNEL_NAMES.index("ng4")
IDX_NG5 = CHANNEL_NAMES.index("ng5")
IDX_NG6 = CHANNEL_NAMES.index("ng6")
IDX_SKIP2 = CHANNEL_NAMES.index("skip2")
IDX_SKIP3 = CHANNEL_NAMES.index("skip3")
IDX_SKIP_TRI = CHANNEL_NAMES.index("skip_tri")
IDX_SYN3 = CHANNEL_NAMES.index("syn3")
IDX_SYN4 = CHANNEL_NAMES.index("syn4")
IDX_CONCEPT_A = CHANNEL_NAMES.index("concept_A")
IDX_CONCEPT_PAIR = CHANNEL_NAMES.index("concept_pair")
IDX_WSP_PHRASE = CHANNEL_NAMES.index("wsp_phrase")
IDX_WSP_FACT = CHANNEL_NAMES.index("wsp_fact")
IDX_DYN_IND2 = CHANNEL_NAMES.index("dyn_ind2")
IDX_DYN_IND3 = CHANNEL_NAMES.index("dyn_ind3")
IDX_DYN_CACHE = CHANNEL_NAMES.index("dyn_cache")
IDX_DYN_REP = CHANNEL_NAMES.index("dyn_rep")

# Default 0-GD standalone probability mixing priors for PureSparse evaluation.
DEFAULT_PURE_SPARSE_PRIORS: tuple[float, ...] = (
    0.10,  # ng2
    0.18,  # ng3
    0.22,  # ng4
    0.16,  # ng5
    0.10,  # ng6
    0.04,  # skip2
    0.02,  # skip3
    0.01,  # skip_tri
    0.01,  # syn3
    0.01,  # syn4
    0.01,  # concept_A
    0.02,  # concept_pair
    0.03,  # wsp_phrase
    0.02,  # wsp_fact
    0.03,  # dyn_ind2
    0.02,  # dyn_ind3
    0.02,  # dyn_cache
    0.00,  # dyn_rep
)


@dataclass
class TableConfig:
    """Capacity sizes for every hashed and dense table."""

    vocab_size: int = 32768
    eos_id: int = 0
    syn_size: int = 128
    concept_size: int = 16384
    dyn_window: int = 256
    max_phrase_len: int = 8
    corpus_tokens: int = 1_000_000_000

    # Direct array widths
    k_ng2: int = 12
    k_syn3: int = 12
    k_concept_nbrs: int = 32
    k_concept_emit: int = 4

    # Power-of-two hash table sizes & candidate widths
    m_ng3: int = 1 << 23
    k_ng3: int = 8
    m_ng4: int = 1 << 24
    k_ng4: int = 6
    m_ng5: int = 1 << 23
    k_ng5: int = 4
    m_ng6: int = 1 << 22
    k_ng6: int = 2
    m_skip2: int = 1 << 22
    k_skip2: int = 6
    m_skip3: int = 1 << 22
    k_skip3: int = 4
    m_skip_tri: int = 1 << 21
    k_skip_tri: int = 4
    m_syn4: int = 1 << 20
    k_syn4: int = 6
    m_cpair: int = 1 << 22
    k_cpair: int = 6
    m_wsp_phr: int = 1 << 18
    k_wsp_phr: int = 4
    m_wsp_fact: int = 1 << 17
    k_wsp_fact: int = 8

    # Dynamic widths
    k_dyn_ind2: int = 8
    k_dyn_ind3: int = 6
    k_dyn_cache: int = 16
    k_dyn_rep: int = 2

    def estimated_bytes(self) -> int:
        """Compute total persistent table buffer byte size without allocating tensors."""
        v = self.vocab_size
        ss = self.syn_size * self.syn_size
        c = self.concept_size
        total = v * (4 + 2 + 2)  # tok_rarity, syn_of_tok, concept_of_tok
        total += v * (1 + 3 * self.k_ng2)
        total += ss * (1 + 3 * self.k_syn3)
        total += c * (3 * self.k_concept_nbrs + 3 * self.k_concept_emit)
        for _, m_attr, k_attr in HASHED_TABLE_SPECS:
            total += int(getattr(self, m_attr)) * (5 + 3 * int(getattr(self, k_attr)))
        return int(total)

    @classmethod
    def tiny_smoke(cls, vocab_size: int = 512, syn_size: int = 16, concept_size: int = 64) -> "TableConfig":
        """Lightweight micro configuration for <10s local unit verification."""
        return cls(
            vocab_size=vocab_size,
            eos_id=0,
            syn_size=syn_size,
            concept_size=concept_size,
            dyn_window=32,
            max_phrase_len=8,
            corpus_tokens=1_000_000,
            m_ng3=1 << 12,
            m_ng4=1 << 12,
            m_ng5=1 << 11,
            m_ng6=1 << 11,
            m_skip2=1 << 11,
            m_skip3=1 << 11,
            m_skip_tri=1 << 10,
            m_syn4=1 << 10,
            m_cpair=1 << 11,
            m_wsp_phr=1 << 10,
            m_wsp_fact=1 << 10,
        )

    @classmethod
    def scale_8gb(cls, corpus_tokens: int = 30_000_000_000) -> "TableConfig":
        """~7.96 GiB scaled configuration guided by Kernel 1 18-channel gate audit."""
        return cls(
            vocab_size=32768,
            eos_id=0,
            syn_size=128,
            concept_size=16384,
            dyn_window=256,
            max_phrase_len=8,
            corpus_tokens=corpus_tokens,
            k_ng2=16,
            k_syn3=8,
            k_concept_nbrs=32,
            k_concept_emit=4,
            m_ng3=1 << 25,
            k_ng3=8,
            m_ng4=1 << 27,
            k_ng4=6,
            m_ng5=1 << 26,
            k_ng5=4,
            m_ng6=1 << 26,
            k_ng6=3,
            m_skip2=1 << 25,
            k_skip2=6,
            m_skip3=1 << 25,
            k_skip3=4,
            m_skip_tri=1 << 25,
            k_skip_tri=4,
            m_syn4=1 << 21,
            k_syn4=4,
            m_cpair=1 << 24,
            k_cpair=6,
            m_wsp_phr=1 << 21,
            k_wsp_phr=4,
            m_wsp_fact=1 << 20,
            k_wsp_fact=8,
        )


HASHED_TABLE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("ng3", "m_ng3", "k_ng3"),
    ("ng4", "m_ng4", "k_ng4"),
    ("ng5", "m_ng5", "k_ng5"),
    ("ng6", "m_ng6", "k_ng6"),
    ("skip2", "m_skip2", "k_skip2"),
    ("skip3", "m_skip3", "k_skip3"),
    ("skip_tri", "m_skip_tri", "k_skip_tri"),
    ("syn4", "m_syn4", "k_syn4"),
    ("concept_pair", "m_cpair", "k_cpair"),
    ("wsp_phrase", "m_wsp_phr", "k_wsp_phr"),
    ("wsp_fact", "m_wsp_fact", "k_wsp_fact"),
)


class SparseTableBankFW(nn.Module):
    """Non-trainable buffer bank housing all 18 sparse, concept, dynamic, and WSP channels."""

    _PROBE_OFFSETS: torch.Tensor

    def __init__(self, cfg: TableConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Vocabulary -> synset / concept mappings & corpus rarity metadata.
        self.register_buffer("syn_of_tok", torch.zeros(cfg.vocab_size, dtype=torch.int16), persistent=True)
        self.register_buffer("concept_of_tok", torch.zeros(cfg.vocab_size, dtype=torch.int16), persistent=True)
        self.register_buffer("tok_rarity", torch.ones(cfg.vocab_size, dtype=torch.float32), persistent=True)

        # Direct bigram table [V, K_ng2].
        self.register_buffer("ng2_cnt", torch.zeros(cfg.vocab_size, dtype=torch.uint8), persistent=True)
        self.register_buffer("ng2_tok", torch.full((cfg.vocab_size, cfg.k_ng2), -1, dtype=torch.int16), persistent=True)
        self.register_buffer("ng2_val", torch.zeros((cfg.vocab_size, cfg.k_ng2), dtype=torch.uint8), persistent=True)

        # Direct synset trigram table [S * S, K_syn3].
        ss = cfg.syn_size * cfg.syn_size
        self.register_buffer("syn3_cnt", torch.zeros(ss, dtype=torch.uint8), persistent=True)
        self.register_buffer("syn3_tok", torch.full((ss, cfg.k_syn3), -1, dtype=torch.int16), persistent=True)
        self.register_buffer("syn3_val", torch.zeros((ss, cfg.k_syn3), dtype=torch.uint8), persistent=True)

        # Two-hop sparse concept graph + concept-to-token emission.
        c = cfg.concept_size
        self.register_buffer("concept_A_idx", torch.full((c, cfg.k_concept_nbrs), -1, dtype=torch.int16), persistent=True)
        self.register_buffer("concept_A_val", torch.zeros((c, cfg.k_concept_nbrs), dtype=torch.uint8), persistent=True)
        self.register_buffer("concept_emit_tok", torch.full((c, cfg.k_concept_emit), -1, dtype=torch.int16), persistent=True)
        self.register_buffer("concept_emit_val", torch.zeros((c, cfg.k_concept_emit), dtype=torch.uint8), persistent=True)

        # Hashed tables (8-way open addressing, cnt == 0 empty sentinel).
        for name, m_attr, k_attr in HASHED_TABLE_SPECS:
            m = int(getattr(cfg, m_attr))
            k = int(getattr(cfg, k_attr))
            self.register_buffer(f"{name}_tag", torch.zeros(m, dtype=torch.int32), persistent=True)
            self.register_buffer(f"{name}_cnt", torch.zeros(m, dtype=torch.uint8), persistent=True)
            self.register_buffer(f"{name}_tok", torch.full((m, k), -1, dtype=torch.int16), persistent=True)
            self.register_buffer(f"{name}_val", torch.zeros((m, k), dtype=torch.uint8), persistent=True)

        self.register_buffer("_probe_offs", torch.arange(8, dtype=torch.int64), persistent=False)
        self.register_buffer("_count_log_shift", torch.zeros((), dtype=torch.float32), persistent=False)

    def set_corpus_count_norm(self, train_corpus_tokens: int) -> None:
        """Adjust count log-scale for asymmetric train-small -> infer-large table hot-swap."""
        ratio = max(1, int(train_corpus_tokens)) / max(1, int(getattr(self.cfg, "corpus_tokens", 1_000_000_000)))
        self._count_log_shift.fill_(math.log(ratio))

    # ------------------------------------------------------------------
    # Serialization & statistics
    # ------------------------------------------------------------------

    def save_tables(self, path: str | Path) -> None:
        """Save config metadata and all registered buffers to disk."""
        payload = {
            "cfg": self.cfg.__dict__,
            "buffers": {k: v.cpu() for k, v in self.named_buffers()},
        }
        torch.save(payload, str(path))

    @classmethod
    def load_tables(cls, path: str | Path, map_location: str | torch.device = "cpu") -> "SparseTableBankFW":
        """Load compiled sparse tables directly onto the requested device."""
        # Read the file through a CPU mmap (no 8 GB RAM copy) and copy buffer by buffer into a bank built on the
        # target device: loading straight to GPU would hold the payload AND the bank there (16 GB peak for 8 GB).
        try:
            payload = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
        except Exception:
            payload = torch.load(str(path), map_location="cpu", weights_only=False)
        cfg = TableConfig(**payload["cfg"])
        with torch.device(map_location):
            bank = cls(cfg)
        bank = bank.to(map_location)
        bufs = payload["buffers"]
        for name, buf in bank.named_buffers():
            if name in bufs:
                buf.copy_(bufs[name].to(device=buf.device, dtype=buf.dtype))
        return bank

    def table_stats(self) -> dict[str, dict[str, int | float]]:
        """Report slot fill, total non-zero token entries, and byte sizes per table."""
        stats: dict[str, dict[str, int | float]] = {}
        total_nz = 0
        total_bytes = 0

        def _rec(name: str, cnt_t: torch.Tensor, tok_t: torch.Tensor, *extra: torch.Tensor) -> None:
            nonlocal total_nz, total_bytes
            occ = int((cnt_t > 0).sum().item())
            nz = int((tok_t >= 0).sum().item())
            nbytes = sum(t.numel() * t.element_size() for t in (cnt_t, tok_t, *extra))
            total_nz += nz
            total_bytes += nbytes
            stats[name] = {
                "buckets": int(cnt_t.shape[0]),
                "occupied": occ,
                "fill_pct": round(100.0 * occ / max(1, int(cnt_t.shape[0])), 2),
                "nonzero_entries": nz,
                "mb": round(nbytes / (1024.0 * 1024.0), 2),
            }

        _rec("ng2", self.ng2_cnt, self.ng2_tok, self.ng2_val)
        _rec("syn3", self.syn3_cnt, self.syn3_tok, self.syn3_val)
        for name, _, _ in HASHED_TABLE_SPECS:
            _rec(
                name,
                getattr(self, f"{name}_cnt"),
                getattr(self, f"{name}_tok"),
                getattr(self, f"{name}_val"),
                getattr(self, f"{name}_tag"),
            )
        ca_nz = int((self.concept_A_idx >= 0).sum().item()) + int((self.concept_emit_tok >= 0).sum().item())
        ca_bytes = (
            self.concept_A_idx.numel() * 2
            + self.concept_A_val.numel()
            + self.concept_emit_tok.numel() * 2
            + self.concept_emit_val.numel()
        )
        total_nz += ca_nz
        total_bytes += ca_bytes
        stats["concept_A"] = {"nonzero_entries": ca_nz, "mb": round(ca_bytes / (1024.0 * 1024.0), 2)}
        stats["_total"] = {
            "nonzero_entries": total_nz,
            "gb": round(total_bytes / (1024.0 ** 3), 3),
        }
        return stats

    # ------------------------------------------------------------------
    # Low-level 4-way probing (GPU/CPU) & WSP hot-swap / deletion
    # ------------------------------------------------------------------

    def _lookup_hashed(
        self,
        name: str,
        hashes_i64: torch.Tensor,
        valid_mask: torch.Tensor,
        rarity_boost: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized 4-way probe over any shape ``[...]``.

        Returns:
            tok_ids: ``[..., K]`` int64 (``-1`` when missed/empty)
            scores:  ``[..., K]`` float32 (``0.0`` when missed/empty)
            probs:   ``[..., K]`` float32 in ``[0, 1]`` for PureSparse mode
        """
        tbl_tag: torch.Tensor = getattr(self, f"{name}_tag")
        tbl_cnt: torch.Tensor = getattr(self, f"{name}_cnt")
        tbl_tok: torch.Tensor = getattr(self, f"{name}_tok")
        tbl_val: torch.Tensor = getattr(self, f"{name}_val")

        mask = tbl_cnt.shape[0] - 1
        orig_shape = hashes_i64.shape
        h = hashes_i64.reshape(-1)
        v = valid_mask.reshape(-1)
        tag = extract_tag_pt(h)

        slots = (h.unsqueeze(-1) + self._probe_offs) & mask  # [N, 4]
        hits4 = v.unsqueeze(-1) & (tbl_cnt[slots] > 0) & (tbl_tag[slots] == tag.unsqueeze(-1))
        any_hit = hits4.any(dim=-1)
        probe_idx = hits4.to(torch.int8).argmax(dim=-1)
        best_slot = slots.gather(1, probe_idx.unsqueeze(-1)).squeeze(-1)

        cand_tok = tbl_tok[best_slot].to(torch.int64)
        cand_val = tbl_val[best_slot]
        cand_cnt = tbl_cnt[best_slot]

        tok_ok = any_hit.unsqueeze(-1) & (cand_tok >= 0)
        cand_tok = torch.where(tok_ok, cand_tok, -1)

        sqrt_p = decode_sqrt_prob_pt(cand_val)
        probs = torch.where(tok_ok, sqrt_p * sqrt_p, 0.0)
        rel = torch.clamp(
            (decode_count_log1p_pt(cand_cnt) + self._count_log_shift) * (1.0 / 5.5), min=0.2, max=2.5
        ).unsqueeze(-1)
        scores = torch.where(tok_ok, sqrt_p * rel, 0.0)
        if rarity_boost:
            tok_clamped = cand_tok.clamp(min=0)
            r_scale = torch.clamp(1.0 + 0.15 * self.tok_rarity[tok_clamped], min=1.0, max=2.5)
            # Runtime hot-swap overrides use high cnt_q (> 180) so counterfactuals cleanly outrank priors.
            ovr = 1.0 + 0.18 * (cand_cnt.to(torch.float32) - 180.0).clamp(min=0.0).unsqueeze(-1)
            scores = scores * r_scale * ovr

        k = cand_tok.shape[-1]
        return (
            cand_tok.reshape(*orig_shape, k),
            scores.reshape(*orig_shape, k),
            probs.reshape(*orig_shape, k),
        )

    def _upsert_hashed_rule(
        self,
        name: str,
        key_hash_u64: int,
        target_tok: int,
        cnt_q: int,
        val_q: int,
        replace: bool = False,
        is_delete: bool = False,
    ) -> bool:
        """Upsert or delete a single rule into 4-way probe table ``name``."""
        tbl_tag: torch.Tensor = getattr(self, f"{name}_tag")
        tbl_cnt: torch.Tensor = getattr(self, f"{name}_cnt")
        tbl_tok: torch.Tensor = getattr(self, f"{name}_tok")
        tbl_val: torch.Tensor = getattr(self, f"{name}_val")

        dev = tbl_cnt.device
        h_u = np.uint64(key_hash_u64 & 0xFFFFFFFFFFFFFFFF)
        tag_i32 = int((h_u >> np.uint64(32)).astype(np.uint32).view(np.int32))
        mask = tbl_cnt.shape[0] - 1
        k_width = tbl_tok.shape[1]

        found_slot = -1
        empty_slot = -1
        for p in range(8):
            s = int((h_u + np.uint64(p)) & np.uint64(mask))
            c = int(tbl_cnt[s].item())
            if c == 0:
                if empty_slot < 0:
                    empty_slot = s
            elif int(tbl_tag[s].item()) == tag_i32:
                found_slot = s
                break

        if is_delete:
            if found_slot < 0:
                return False
            row_tok = tbl_tok[found_slot]
            row_val = tbl_val[found_slot]
            if replace:
                tbl_cnt[found_slot] = 0
                tbl_tag[found_slot] = 0
                row_tok.fill_(-1)
                row_val.zero_()
                return True
            match = row_tok == int(target_tok)
            if bool(match.any().item()):
                keep_idx = (~match).nonzero(as_tuple=False).squeeze(-1)
                new_tok = torch.full((k_width,), -1, dtype=torch.int16, device=dev)
                new_val = torch.zeros((k_width,), dtype=torch.uint8, device=dev)
                n_keep = int(keep_idx.numel())
                if n_keep > 0:
                    new_tok[:n_keep] = row_tok[keep_idx]
                    new_val[:n_keep] = row_val[keep_idx]
                else:
                    tbl_cnt[found_slot] = 0
                    tbl_tag[found_slot] = 0
                tbl_tok[found_slot] = new_tok
                tbl_val[found_slot] = new_val
                return True
            return False

        slot = found_slot if found_slot >= 0 else empty_slot
        if slot < 0:
            # Bucket window full: overwrite probe 0 slot rather than dropping explicit KB rule.
            slot = int(h_u & np.uint64(mask))
            found_slot = -1

        if found_slot < 0 or replace:
            tbl_tag[slot] = tag_i32
            tbl_cnt[slot] = max(1, int(cnt_q))
            tbl_tok[slot].fill_(-1)
            tbl_val[slot].zero_()
            tbl_tok[slot, 0] = int(target_tok)
            tbl_val[slot, 0] = int(val_q)
            return True

        # Append / update candidate inside existing bucket up to k_width.
        tbl_cnt[slot] = max(int(tbl_cnt[slot].item()), max(1, int(cnt_q)))
        row_tok = tbl_tok[slot]
        row_val = tbl_val[slot]
        same = row_tok == int(target_tok)
        if bool(same.any().item()):
            idx0 = int(same.nonzero(as_tuple=False)[0].item())
            row_val[idx0] = max(int(row_val[idx0].item()), int(val_q))
            return True
        empty = row_tok < 0
        if bool(empty.any().item()):
            idx0 = int(empty.nonzero(as_tuple=False)[0].item())
        else:
            idx0 = int(row_val.argmin().item())
        row_tok[idx0] = int(target_tok)
        row_val[idx0] = int(val_q)
        return True

    def hot_swap_wsp(
        self,
        rules: Iterable[CompiledRule],
        replace_existing: bool = True,
    ) -> dict[str, int]:
        """Inject, overwrite, or delete compiled WSP rules cleanly at runtime."""
        applied = 0
        deleted = 0
        for r in rules:
            tbl_name = "wsp_phrase" if r.channel == "phrase" else "wsp_fact"
            ok = self._upsert_hashed_rule(
                name=tbl_name,
                key_hash_u64=r.key_hash,
                target_tok=r.target_tok,
                cnt_q=r.cnt_q,
                val_q=r.val_q,
                replace=replace_existing,
                is_delete=r.is_delete,
            )
            if ok:
                if r.is_delete:
                    deleted += 1
                else:
                    applied += 1
        return {"applied": applied, "deleted": deleted}

    # ------------------------------------------------------------------
    # Vectorized chunk lookup across all 18 channels
    # ------------------------------------------------------------------

    @torch.no_grad()
    def lookup_chunk(
        self,
        tokens: torch.Tensor,
        t0: int,
        t1: int,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
        """Query all 18 channels for sequence slice ``[t0 : t1]`` over batch ``tokens [B, T]``.

        Returns:
            cand_toks: list of 18 tensors ``[N, K_c]`` int64 (``-1`` pad), ``N = B * (t1 - t0)``
            cand_scrs: list of 18 tensors ``[N, K_c]`` float32 weighted signal scores
            cand_prbs: list of 18 tensors ``[N, K_c]`` float32 smoothed prob estimates (for PureSparse)
            hit_flags: ``[N, NUM_CHANNELS]`` float32 binary hit indicator per channel
        """
        bsz, seq_len = tokens.shape
        dev = tokens.device
        eos_id = int(self.cfg.eos_id)
        ct = t1 - t0
        n_pos = bsz * ct

        # Sanitized token indices and per-token same-document IDs.
        tok_clamped = tokens.clamp(min=0, max=self.cfg.vocab_size - 1)
        is_boundary = (tokens == eos_id) | (tokens < 0)
        doc_ids = F.pad(is_boundary.to(torch.int32).cumsum(dim=1)[:, :-1], (1, 0), value=0)

        syns = self.syn_of_tok[tok_clamped].to(torch.int64)
        concepts = self.concept_of_tok[tok_clamped].to(torch.int64)

        q = torch.arange(t0, t1, device=dev, dtype=torch.int64)  # [C_t]
        doc_q = doc_ids[:, q]  # [B, C_t]
        x_m1 = tokens[:, q]  # [B, C_t]  (token at position t = context end)
        non_eos_q = (x_m1 != eos_id) & (x_m1 >= 0)

        def _lag(offset: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            """Return shifted (tok, syn, concept, same_doc_non_eos) at q - offset."""
            idx = (q - offset).clamp(min=0)
            in_bounds = (q - offset) >= 0
            tok_l = tokens[:, idx]
            syn_l = syns[:, idx]
            con_l = concepts[:, idx]
            ok = in_bounds.unsqueeze(0) & non_eos_q & (doc_ids[:, idx] == doc_q) & (tok_l != eos_id) & (tok_l >= 0)
            return tok_l.clamp(min=0), syn_l, con_l, ok

        t_m1 = x_m1.clamp(min=0)
        s_m1 = syns[:, q]
        c_m1 = concepts[:, q]
        t_m2, s_m2, c_m2, ok2 = _lag(1)
        t_m3, s_m3, c_m3, ok3 = _lag(2)
        t_m4, _, _, ok4 = _lag(3)
        t_m5, _, _, ok5 = _lag(4)
        ok3_all = ok2 & ok3
        ok4_all = ok3_all & ok4
        ok5_all = ok4_all & ok5

        cand_toks: list[torch.Tensor] = [torch.empty(0)] * NUM_CHANNELS
        cand_scrs: list[torch.Tensor] = [torch.empty(0)] * NUM_CHANNELS
        cand_prbs: list[torch.Tensor] = [torch.empty(0)] * NUM_CHANNELS

        # 0: ng2 direct table [V, K_ng2] (safe on eos starter token too if >= 0).
        valid_ng2 = x_m1 >= 0
        t2_flat = t_m1.reshape(-1)
        ng2_t = self.ng2_tok[t2_flat].to(torch.int64)
        ng2_ok = valid_ng2.reshape(-1).unsqueeze(-1) & (ng2_t >= 0)
        ng2_sp = decode_sqrt_prob_pt(self.ng2_val[t2_flat])
        ng2_rel = torch.clamp(
            (decode_count_log1p_pt(self.ng2_cnt[t2_flat]) + self._count_log_shift) * (1.0 / 5.5), 0.2, 2.5
        ).unsqueeze(-1)
        cand_toks[IDX_NG2] = torch.where(ng2_ok, ng2_t, -1)
        cand_scrs[IDX_NG2] = torch.where(ng2_ok, ng2_sp * ng2_rel, 0.0)
        cand_prbs[IDX_NG2] = torch.where(ng2_ok, ng2_sp * ng2_sp, 0.0)

        def _set_hashed(chan_idx: int, tbl_name: str, hashes: torch.Tensor, valid: torch.Tensor) -> None:
            t_r, s_r, p_r = self._lookup_hashed(tbl_name, hashes, valid)
            cand_toks[chan_idx] = t_r.reshape(n_pos, -1)
            cand_scrs[chan_idx] = s_r.reshape(n_pos, -1)
            cand_prbs[chan_idx] = p_r.reshape(n_pos, -1)

        # 1..4: n-grams (ng3..ng6).
        _set_hashed(IDX_NG3, "ng3", hash_pack4_pt(CHAN_NG3, t_m2, t_m1), ok2)
        _set_hashed(IDX_NG4, "ng4", hash_pack4_pt(CHAN_NG4, t_m3, t_m2, t_m1), ok3_all)
        _set_hashed(IDX_NG5, "ng5", hash_pack4_pt(CHAN_NG5, t_m4, t_m3, t_m2, t_m1), ok4_all)
        _set_hashed(IDX_NG6, "ng6", hash_ng6_pt(t_m5, t_m4, t_m3, t_m2, t_m1), ok5_all)

        # 5..7: skip-grams.
        _set_hashed(IDX_SKIP2, "skip2", hash_pack4_pt(CHAN_SKIP2, t_m3, t_m1), ok3)
        _set_hashed(IDX_SKIP3, "skip3", hash_pack4_pt(CHAN_SKIP3, t_m4, t_m1), ok4)
        _set_hashed(IDX_SKIP_TRI, "skip_tri", hash_pack4_pt(CHAN_SKIP_TRI, t_m4, t_m2), ok4 & ok2)

        # 8..9: synset chains (syn3 direct + syn4 hashed).
        s_idx = (s_m2 * self.cfg.syn_size + s_m1).reshape(-1)
        syn3_t = self.syn3_tok[s_idx].to(torch.int64)
        syn3_ok = ok2.reshape(-1).unsqueeze(-1) & (syn3_t >= 0)
        syn3_sp = decode_sqrt_prob_pt(self.syn3_val[s_idx])
        syn3_rel = torch.clamp(
            (decode_count_log1p_pt(self.syn3_cnt[s_idx]) + self._count_log_shift) * (1.0 / 5.5), 0.2, 2.5
        ).unsqueeze(-1)
        cand_toks[IDX_SYN3] = torch.where(syn3_ok, syn3_t, -1)
        cand_scrs[IDX_SYN3] = torch.where(syn3_ok, syn3_sp * syn3_rel, 0.0)
        cand_prbs[IDX_SYN3] = torch.where(syn3_ok, syn3_sp * syn3_sp, 0.0)

        _set_hashed(IDX_SYN4, "syn4", hash_pack4_pt(CHAN_SYN4, s_m3, s_m2, s_m1), ok3_all)

        # 10: concept_A two-hop sparse concept walk (last 2 valid concepts -> top neighbors -> emitted tokens).
        c1_flat = c_m1.reshape(-1)
        c2_flat = c_m2.reshape(-1)
        ok_c1 = non_eos_q.reshape(-1)
        ok_c2 = ok2.reshape(-1)

        nbr_1 = self.concept_A_idx[c1_flat, :8].to(torch.int64)  # [N, 8]
        val_1 = self.concept_A_val[c1_flat, :8].to(torch.float32) * (1.0 / 255.0)
        nbr_2 = self.concept_A_idx[c2_flat, :4].to(torch.int64)  # [N, 4]
        val_2 = self.concept_A_val[c2_flat, :4].to(torch.float32) * (0.65 / 255.0)

        nbr_all = torch.cat([nbr_1, nbr_2], dim=-1)  # [N, 12]
        nbr_w = torch.cat([val_1, val_2], dim=-1)
        nbr_ok = torch.cat(
            [ok_c1.unsqueeze(-1) & (nbr_1 >= 0), ok_c2.unsqueeze(-1) & (nbr_2 >= 0)],
            dim=-1,
        )
        nbr_clamped = nbr_all.clamp(min=0)
        emit_tok = self.concept_emit_tok[nbr_clamped, :2].to(torch.int64).reshape(n_pos, 24)
        emit_val = (
            self.concept_emit_val[nbr_clamped, :2].to(torch.float32) * (1.0 / 255.0) * nbr_w.unsqueeze(-1)
        ).reshape(n_pos, 24)
        emit_ok = (nbr_ok.unsqueeze(-1).expand(-1, -1, 2).reshape(n_pos, 24)) & (emit_tok >= 0)
        cand_toks[IDX_CONCEPT_A] = torch.where(emit_ok, emit_tok, -1)
        cand_scrs[IDX_CONCEPT_A] = torch.where(emit_ok, emit_val, 0.0)
        cand_prbs[IDX_CONCEPT_A] = torch.where(emit_ok, emit_val * emit_val * 0.25, 0.0)

        # 11: concept_pair multi-offset corpus associations (c_{t - d}, c_t) for d in {1, 2, 4, 8}.
        cp_offsets = (1, 2, 4, 8)
        cp_t_list, cp_s_list, cp_p_list = [], [], []
        for idx_o, d in enumerate(cp_offsets):
            _, _, c_prev, ok_prev = _lag(d)
            t_d, s_d, p_d = self._lookup_hashed(
                "concept_pair", hash_pack4_pt(CHAN_CONCEPT_PAIR, c_prev, c_m1), ok_prev
            )
            decay = 1.0 / (1.0 + 0.15 * idx_o)
            cp_t_list.append(t_d.reshape(n_pos, -1))
            cp_s_list.append(s_d.reshape(n_pos, -1) * decay)
            cp_p_list.append(p_d.reshape(n_pos, -1) * decay)
        cand_toks[IDX_CONCEPT_PAIR] = torch.cat(cp_t_list, dim=-1)
        cand_scrs[IDX_CONCEPT_PAIR] = torch.cat(cp_s_list, dim=-1)
        cand_prbs[IDX_CONCEPT_PAIR] = torch.cat(cp_p_list, dim=-1)

        # 12: wsp_phrase (variable length 2..max_phrase_len, keeping longest matching rule per position).
        k_phr = self.cfg.k_wsp_phr
        best_phr_t = torch.full((n_pos, k_phr), -1, dtype=torch.int64, device=dev)
        best_phr_s = torch.zeros((n_pos, k_phr), dtype=torch.float32, device=dev)
        best_phr_p = torch.zeros((n_pos, k_phr), dtype=torch.float32, device=dev)
        max_plen = self.cfg.max_phrase_len
        for plen in range(2, max_plen + 1):
            # Sequence ending at q: positions q - plen + 1 .. q.
            p_offs = torch.arange(plen - 1, -1, -1, device=dev, dtype=torch.int64)
            p_idx = q.unsqueeze(-1) - p_offs.unsqueeze(0)  # [C_t, plen]
            in_rng = (p_idx[:, 0] >= 0)  # oldest index non-negative
            p_safe = p_idx.clamp(min=0)
            seq_p = tokens[:, p_safe]  # [B, C_t, plen]
            doc_p = doc_ids[:, p_safe]
            valid_p = (
                in_rng.unsqueeze(0)
                & non_eos_q
                & ((doc_p == doc_q.unsqueeze(-1)).all(dim=-1))
                & ((seq_p != eos_id) & (seq_p >= 0)).all(dim=-1)
            )
            h_p = hash_seq_pt(CHAN_WSP_PHRASE, seq_p.clamp(min=0))
            pt_l, ps_l, pp_l = self._lookup_hashed("wsp_phrase", h_p, valid_p, rarity_boost=True)
            pt_l = pt_l.reshape(n_pos, k_phr)
            ps_l = ps_l.reshape(n_pos, k_phr)
            pp_l = pp_l.reshape(n_pos, k_phr)
            hit_l = (pt_l >= 0).any(dim=-1, keepdim=True)
            best_phr_t = torch.where(hit_l, pt_l, best_phr_t)
            best_phr_s = torch.where(hit_l, ps_l * (1.0 + 0.05 * plen), best_phr_s)
            best_phr_p = torch.where(hit_l, pp_l, best_phr_p)
        cand_toks[IDX_WSP_PHRASE] = best_phr_t
        cand_scrs[IDX_WSP_PHRASE] = best_phr_s
        cand_prbs[IDX_WSP_PHRASE] = best_phr_p

        # 13: wsp_fact (clean paraphrase window over anchor a in 0..3 x offset d in 1..12).
        k_wf = self.cfg.k_wsp_fact
        n_wf_d = 12
        wf_d = torch.arange(1, n_wf_d + 1, device=dev, dtype=torch.int64)
        best_wf_t = torch.full((n_pos, k_wf), -1, dtype=torch.int64, device=dev)
        best_wf_s = torch.zeros((n_pos, k_wf), dtype=torch.float32, device=dev)
        best_wf_p = torch.zeros((n_pos, k_wf), dtype=torch.float32, device=dev)

        for a in range(4):
            j_raw = q - a
            j_ok = j_raw >= 0
            j_safe = j_raw.clamp(min=0)
            tok_j = tokens[:, j_safe]
            con_j = concepts[:, j_safe]
            valid_j = (
                j_ok.unsqueeze(0)
                & non_eos_q
                & (doc_ids[:, j_safe] == doc_q)
                & (tok_j != eos_id)
                & (tok_j >= 0)
            )
            i_raw = j_raw.unsqueeze(-1) - wf_d.unsqueeze(0)  # [C_t, 12]
            i_ok = i_raw >= 0
            i_safe = i_raw.clamp(min=0)
            tok_i = tokens[:, i_safe]
            con_i = concepts[:, i_safe]
            valid_ij = (
                valid_j.unsqueeze(-1)
                & i_ok.unsqueeze(0)
                & (doc_ids[:, i_safe] == doc_q.unsqueeze(-1))
                & (tok_i != eos_id)
                & (tok_i >= 0)
                & (con_i != con_j.unsqueeze(-1))
            )
            h_wf = hash_pack4_pt(CHAN_WSP_FACT, con_i, con_j.unsqueeze(-1).expand_as(con_i))
            wt, ws, wp = self._lookup_hashed("wsp_fact", h_wf, valid_ij, rarity_boost=True)
            # Suppress candidates already emitted in (j .. q] so answers don't repeat infinitely.
            wt_flat = wt.reshape(n_pos, n_wf_d, k_wf)
            ws_flat = ws.reshape(n_pos, n_wf_d, k_wf)
            wp_flat = wp.reshape(n_pos, n_wf_d, k_wf)

            already = torch.zeros_like(wt_flat, dtype=torch.bool)
            check_lags = range(a + 1) if a == 0 else range(a)
            for m in check_lags:
                xm = tokens[:, (q - m).clamp(min=0)].reshape(n_pos, 1, 1)
                already = already | (wt_flat == xm)
            wt_flat = torch.where(already, -1, wt_flat)
            ws_flat = torch.where(already, 0.0, ws_flat)
            wp_flat = torch.where(already, 0.0, wp_flat)

            # Pick the highest-scoring hit across offsets d=1..12 (tie-broken to smallest a/d).
            pair_strength = ws_flat.max(dim=-1).values  # [N, 12]
            best_d_idx = pair_strength.argmax(dim=-1)  # [N]
            b_idx = torch.arange(n_pos, device=dev)
            hit_t = wt_flat[b_idx, best_d_idx]  # [N, K_wf]
            hit_s = ws_flat[b_idx, best_d_idx] * (1.0 / (1.0 + 0.03 * a))
            hit_p = wp_flat[b_idx, best_d_idx]
            improved = hit_s.max(dim=-1, keepdim=True).values > best_wf_s.max(dim=-1, keepdim=True).values
            best_wf_t = torch.where(improved, hit_t, best_wf_t)
            best_wf_s = torch.where(improved, hit_s, best_wf_s)
            best_wf_p = torch.where(improved, hit_p, best_wf_p)

        cand_toks[IDX_WSP_FACT] = best_wf_t
        cand_scrs[IDX_WSP_FACT] = best_wf_s
        cand_prbs[IDX_WSP_FACT] = best_wf_p

        # 14..17: Causal banded sliding-window dynamic channels (zero .nonzero(), fixed K).
        win = self.cfg.dyn_window
        d_win = torch.arange(1, win + 1, device=dev, dtype=torch.int64)  # [W]
        j_ind_raw = q.unsqueeze(-1) - d_win.unsqueeze(0)  # [C_t, W]
        j_ind_ok = j_ind_raw >= 0
        j_ind = j_ind_raw.clamp(min=0)

        tok_j = tokens[:, j_ind]  # [B, C_t, W]
        doc_j = doc_ids[:, j_ind]
        nxt_idx = (j_ind_raw + 1).clamp(min=0, max=seq_len - 1)
        nxt_j = tokens[:, nxt_idx]
        doc_nxt = doc_ids[:, nxt_idx]

        # Valid induction source: j+1 <= q, same doc across j..j+1..q, non-eos.
        base_ind_ok = (
            j_ind_ok.unsqueeze(0)
            & non_eos_q.unsqueeze(-1)
            & (doc_j == doc_q.unsqueeze(-1))
            & (doc_nxt == doc_q.unsqueeze(-1))
            & (tok_j != eos_id)
            & (nxt_j != eos_id)
            & (tok_j >= 0)
            & (nxt_j >= 0)
        )
        decay_w = torch.exp(-d_win.to(torch.float32) * (1.0 / 64.0)).view(1, 1, win)

        # 14: dyn_ind2 (matches x_j == x_q -> predicts x_{j+1}).
        m_ind2 = base_ind_ok & (tok_j == x_m1.unsqueeze(-1))
        w_ind2 = torch.where(m_ind2, decay_w, 0.0).reshape(n_pos, win)
        top_w2, top_i2 = torch.topk(w_ind2, k=self.cfg.k_dyn_ind2, dim=-1)
        nxt_flat = nxt_j.reshape(n_pos, win)
        t_i2 = nxt_flat.gather(1, top_i2)
        ok_i2 = (top_w2 > 0.0) & (t_i2 >= 0)
        cand_toks[IDX_DYN_IND2] = torch.where(ok_i2, t_i2, -1)
        cand_scrs[IDX_DYN_IND2] = torch.where(ok_i2, top_w2, 0.0)
        cand_prbs[IDX_DYN_IND2] = torch.where(ok_i2, top_w2 * 0.5, 0.0)

        # 15: dyn_ind3 (matches x_{j-1} == x_{q-1} and x_j == x_q -> predicts x_{j+1}).
        jm1_raw = j_ind_raw - 1
        jm1_ok = jm1_raw >= 0
        jm1 = jm1_raw.clamp(min=0)
        tok_jm1 = tokens[:, jm1]
        doc_jm1 = doc_ids[:, jm1]
        m_ind3 = (
            m_ind2
            & jm1_ok.unsqueeze(0)
            & ok2.unsqueeze(-1)
            & (doc_jm1 == doc_q.unsqueeze(-1))
            & (tok_jm1 == t_m2.unsqueeze(-1))
        )
        w_ind3 = torch.where(m_ind3, decay_w * 1.25, 0.0).reshape(n_pos, win)
        top_w3, top_i3 = torch.topk(w_ind3, k=self.cfg.k_dyn_ind3, dim=-1)
        t_i3 = nxt_flat.gather(1, top_i3)
        ok_i3 = (top_w3 > 0.0) & (t_i3 >= 0)
        cand_toks[IDX_DYN_IND3] = torch.where(ok_i3, t_i3, -1)
        cand_scrs[IDX_DYN_IND3] = torch.where(ok_i3, top_w3, 0.0)
        cand_prbs[IDX_DYN_IND3] = torch.where(ok_i3, top_w3 * 0.6, 0.0)

        # 16: dyn_cache (causal recency over tokens at [q - win + 1 .. q] in same doc).
        c_offs = torch.arange(0, win, device=dev, dtype=torch.int64)
        jc_raw = q.unsqueeze(-1) - c_offs.unsqueeze(0)
        jc_ok = jc_raw >= 0
        tok_jc = tokens[:, jc_raw.clamp(min=0)]
        doc_jc = doc_ids[:, jc_raw.clamp(min=0)]
        m_cache = (
            jc_ok.unsqueeze(0)
            & non_eos_q.unsqueeze(-1)
            & (doc_jc == doc_q.unsqueeze(-1))
            & (tok_jc != eos_id)
            & (tok_jc >= 0)
        )
        rarity_jc = self.tok_rarity[tok_jc.clamp(min=0, max=self.cfg.vocab_size - 1)].clamp(min=0.5, max=6.0)
        w_cache = torch.where(
            m_cache,
            rarity_jc * torch.exp(-c_offs.to(torch.float32) * (1.0 / 64.0)).view(1, 1, win),
            0.0,
        ).reshape(n_pos, win)
        top_wc, top_ic = torch.topk(w_cache, k=self.cfg.k_dyn_cache, dim=-1)
        t_ic = tok_jc.reshape(n_pos, win).gather(1, top_ic)
        ok_ic = (top_wc > 0.0) & (t_ic >= 0)
        cand_toks[IDX_DYN_CACHE] = torch.where(ok_ic, t_ic, -1)
        cand_scrs[IDX_DYN_CACHE] = torch.where(ok_ic, top_wc, 0.0)
        cand_prbs[IDX_DYN_CACHE] = torch.where(ok_ic, top_wc * 0.25, 0.0)

        # 17: dyn_rep (immediate self & lag-1 repeat marker [x_q, x_{q-1}]).
        t_rep = torch.stack(
            [
                torch.where(non_eos_q, t_m1, -1),
                torch.where(ok2, t_m2, -1),
            ],
            dim=-1,
        ).reshape(n_pos, 2)
        s_rep = torch.stack(
            [
                non_eos_q.to(torch.float32),
                ok2.to(torch.float32) * 0.5,
            ],
            dim=-1,
        ).reshape(n_pos, 2)
        cand_toks[IDX_DYN_REP] = t_rep
        cand_scrs[IDX_DYN_REP] = s_rep
        cand_prbs[IDX_DYN_REP] = torch.zeros_like(s_rep)

        hit_flags = torch.stack([(ct_i >= 0).any(dim=-1).to(torch.float32) for ct_i in cand_toks], dim=-1)
        return cand_toks, cand_scrs, cand_prbs, hit_flags

    # ------------------------------------------------------------------
    # Logit fusion & 0-GD PureSparse evaluation
    # ------------------------------------------------------------------

    def fuse_chunk(
        self,
        nn_logits_chunk: torch.Tensor,
        gates_chunk: torch.Tensor,
        cand_toks: list[torch.Tensor],
        cand_scrs: list[torch.Tensor],
    ) -> torch.Tensor:
        """Scatter-add gated channel scores into neural logits ``[N, V]``."""
        base = nn_logits_chunk.to(torch.float32)
        n_pos, vocab = base.shape
        g_flat = gates_chunk.to(torch.float32).reshape(n_pos, NUM_CHANNELS)

        idx_parts: list[torch.Tensor] = []
        val_parts: list[torch.Tensor] = []
        for c_idx in range(NUM_CHANNELS):
            tok_c = cand_toks[c_idx]
            scr_c = cand_scrs[c_idx]
            valid = tok_c >= 0
            idx_safe = tok_c.clamp(min=0, max=vocab - 1)
            weighted = scr_c * g_flat[:, c_idx : c_idx + 1]
            val_safe = torch.where(valid, weighted, 0.0)
            idx_parts.append(idx_safe)
            val_parts.append(val_safe)

        all_idx = torch.cat(idx_parts, dim=-1)
        all_val = torch.cat(val_parts, dim=-1)
        return base.scatter_add(1, all_idx, all_val)

    @torch.no_grad()
    def pure_sparse_probs_chunk(
        self,
        cand_toks: list[torch.Tensor],
        cand_prbs: list[torch.Tensor],
        priors: tuple[float, ...] = DEFAULT_PURE_SPARSE_PRIORS,
        eps: float = 1e-5,
        unigram_weight: float = 0.08,
    ) -> torch.Tensor:
        """Compute normalized 0-GD PureSparse probability distribution ``[N, V]``."""
        n_pos = cand_toks[0].shape[0]
        vocab = self.cfg.vocab_size
        dev = cand_toks[0].device

        # Back off misses to corpus unigram recovered from tok_rarity rather than flat 1/V uniform.
        uni_p = torch.exp(-self.tok_rarity.to(torch.float32))
        uni_p = uni_p / uni_p.sum().clamp(min=1e-12)
        base_p = unigram_weight * uni_p + eps / vocab
        probs = base_p.unsqueeze(0).repeat(n_pos, 1)

        idx_parts, val_parts = [], []
        for c_idx in range(NUM_CHANNELS):
            w_c = float(priors[c_idx])
            if w_c <= 0.0:
                continue
            tok_c = cand_toks[c_idx]
            prb_c = cand_prbs[c_idx]
            valid = tok_c >= 0
            idx_parts.append(tok_c.clamp(min=0, max=vocab - 1))
            val_parts.append(torch.where(valid, prb_c * w_c, 0.0))

        if idx_parts:
            all_idx = torch.cat(idx_parts, dim=-1)
            all_val = torch.cat(val_parts, dim=-1)
            probs = probs.scatter_add(1, all_idx, all_val)
        return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    @torch.no_grad()
    def trace_step(
        self,
        tokens: torch.Tensor,
        gates_last: torch.Tensor,
        top_k_per_chan: int = 3,
    ) -> dict[str, list[tuple[int, float]]]:
        """Inspect per-channel weighted contributions at the final token position."""
        bsz, seq_len = tokens.shape
        if bsz != 1:
            raise ValueError("trace_step expects batch size 1.")
        cand_toks, cand_scrs, _, _ = self.lookup_chunk(tokens, seq_len - 1, seq_len)
        g = gates_last.reshape(NUM_CHANNELS)
        out: dict[str, list[tuple[int, float]]] = {}
        for c_idx, name in enumerate(CHANNEL_NAMES):
            t_c = cand_toks[c_idx][0]
            s_c = (cand_scrs[c_idx][0] * g[c_idx]).to(torch.float32)
            # Aggregate duplicates cleanly per token.
            per_tok: dict[int, float] = {}
            for tv, sv in zip(t_c.tolist(), s_c.tolist()):
                if tv >= 0 and sv != 0.0:
                    per_tok[tv] = per_tok.get(tv, 0.0) + sv
            ranked = sorted(per_tok.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k_per_chan]
            if ranked:
                out[name] = ranked
        return out
