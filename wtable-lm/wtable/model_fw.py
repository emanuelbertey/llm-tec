"""Hybrid Sparse-Table + Continuous Transformer LM v2 for FineWeb-Edu.

Combines:
  - 6-layer modern continuous core (GQA 6Q:2KV, QK-Norm, RoPE theta=100k, SwiGLU, RMSNorm)
  - Document-isolated block-diagonal attention & causal Engram short-conv across <|eos|>
  - Mid-layer Engram memory fusion (layer 2) aggregating 4 sparse/dynamic/WSP streams
    via cosine-gated semantic vectors + 4-tap depthwise conv (strictly 0 on WSP misses)
  - Late 18-channel context-adaptive logit fusion with collapse-proof WSP soft floors
  - Full KV-Cache ``prefill`` + O(1) ``decode_step`` matching parallel ``forward()``
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # torch >= 2.5
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
except ImportError:  # pragma: no cover
    create_block_mask = flex_attention = None

from sparse_engine import (
    IDX_CONCEPT_A,
    IDX_CONCEPT_PAIR,
    IDX_DYN_CACHE,
    IDX_DYN_IND2,
    IDX_DYN_IND3,
    IDX_DYN_REP,
    IDX_NG2,
    IDX_NG3,
    IDX_NG4,
    IDX_NG5,
    IDX_NG6,
    IDX_SKIP2,
    IDX_SKIP3,
    IDX_SKIP_TRI,
    IDX_SYN3,
    IDX_SYN4,
    IDX_WSP_FACT,
    IDX_WSP_PHRASE,
    NUM_CHANNELS,
    SparseTableBankFW,
)


# Four non-overlapping semantic streams fed into mid-layer EngramMemoryBlock.
ENGRAM_STREAMS: tuple[tuple[int, ...], ...] = (
    (IDX_NG2, IDX_NG3, IDX_NG4, IDX_NG5, IDX_NG6, IDX_SKIP2, IDX_SKIP3, IDX_SKIP_TRI),
    (IDX_SYN3, IDX_SYN4, IDX_CONCEPT_A, IDX_CONCEPT_PAIR),
    (IDX_WSP_PHRASE, IDX_WSP_FACT),
    (IDX_DYN_IND2, IDX_DYN_IND3, IDX_DYN_CACHE),
)


@dataclass
class ModelConfig:
    """Hyperparameters for HybridFineWebLM v2."""

    vocab_size: int = 32768
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int = 2
    d_ff: int = 1152
    engram_layer: int = 2
    max_seq_len: int = 512
    chunk_t: int = 64
    chan_dropout: float = 0.12
    rope_theta: float = 100_000.0
    eos_id: int = 0
    # Optional modded-nanogpt-style variants (all off = Phase 0/2 baseline architecture).
    value_embeds: int = 0  # n extra token->V embeddings, added to V in the first n and last n layers
    unet_skips: bool = False  # layer i output added (learned weight) before layer L-1-i
    mlp_act: str = "swiglu"  # "swiglu" | "relu2" (relu^2 MLP with 1.5x d_ff: same params)
    logit_softcap: float = 0.0  # >0: cap * tanh(nn_logits / cap) before the table fusion
    zero_init_proj: bool = False  # zero-init attention o_proj and MLP w_down
    no_tables: bool = False  # baseline: same backbone, no table lookup / Engram / gates (logits = NN logits only)

    @classmethod
    def scale_100m(cls, vocab_size: int = 32768, max_seq_len: int = 1024, eos_id: int = 0) -> "ModelConfig":
        """Phase 2 ``HybridFineWebLM-100M``: 12L, d=768, GQA 12Q:4KV, d_ff=2048.

        ~103M trainable params (embedding 25.2M + blocks 75.5M + Engram/gates 2.6M). The single Engram block sits
        after layer 4 of 12, the same relative depth as the pilot (layer 2 of 6).
        """
        return cls(
            vocab_size=vocab_size,
            d_model=768,
            n_layers=12,
            n_heads=12,
            n_kv_heads=4,
            d_ff=2048,
            engram_layer=4,
            max_seq_len=max_seq_len,
            chunk_t=64,
            chan_dropout=0.12,
            rope_theta=100_000.0,
            eos_id=eos_id,
        )

    @classmethod
    def tiny_smoke(cls, vocab_size: int = 512, max_seq_len: int = 64) -> "ModelConfig":
        """Compact configuration for <10s local unit verification."""
        return cls(
            vocab_size=vocab_size,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            engram_layer=1,
            max_seq_len=max_seq_len,
            chunk_t=16,
            chan_dropout=0.0,
            rope_theta=10_000.0,
            eos_id=0,
        )


@dataclass
class KVCache:
    """Incremental key/value cache plus Engram causal short-conv history."""

    k_layers: list[torch.Tensor | None]
    v_layers: list[torch.Tensor | None]
    doc_ids: torch.Tensor | None
    engram_hist: torch.Tensor | None  # [B, 3, d_model]
    engram_doc_hist: torch.Tensor | None  # [B, 3]
    seq_len: int = 0

    @classmethod
    def empty(cls, n_layers: int) -> "KVCache":
        return cls(
            k_layers=[None] * n_layers,
            v_layers=[None] * n_layers,
            doc_ids=None,
            engram_hist=None,
            engram_doc_hist=None,
            seq_len=0,
        )


def compute_doc_ids(tokens: torch.Tensor, eos_id: int) -> torch.Tensor:
    """Assign cumulative document IDs so ``<|eos|>`` resets context cleanly."""
    is_boundary = (tokens == eos_id) | (tokens < 0)
    return is_boundary.to(torch.int32).cumsum(dim=1)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * self.weight


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to ``[B, H, T, D_h]``."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


class CausalSelfAttention(nn.Module):
    """Grouped-Query Attention with QK-Norm, RoPE, doc-boundary mask, and KV cache."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0 or cfg.n_heads % cfg.n_kv_heads != 0:
            raise ValueError("Invalid d_model / n_heads / n_kv_heads divisibility.")
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        kv_dim = self.n_kv_heads * self.head_dim

        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.ve_lambda = nn.Parameter(torch.tensor(0.5)) if cfg.value_embeds > 0 else None
        self.xla_flash = False  # TPU: Pallas flash attention with doc segment ids (set by enable_xla_flash)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        doc_ids_cur: torch.Tensor,
        doc_ids_all: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        layer_idx: int = 0,
        block_mask=None,
        ve: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t_new, d = x.shape
        q = self.q_proj(x).view(b, t_new, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t_new, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x)
        if ve is not None and self.ve_lambda is not None:
            v = v + self.ve_lambda.to(v.dtype) * ve.to(v.dtype)
        v = v.view(b, t_new, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(self.q_norm(q), cos, sin)
        k = _apply_rope(self.k_norm(k), cos, sin)

        if kv_cache is not None:
            k_prev = kv_cache.k_layers[layer_idx]
            v_prev = kv_cache.v_layers[layer_idx]
            if k_prev is not None and v_prev is not None:
                k = torch.cat([k_prev, k], dim=2)
                v = torch.cat([v_prev, v], dim=2)
            kv_cache.k_layers[layer_idx] = k
            kv_cache.v_layers[layer_idx] = v

        k_rep = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
        v_rep = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v

        if self.xla_flash and kv_cache is None:  # TPU full-sequence path: causal + same-doc via segment ids
            from torch_xla.experimental.custom_kernel import flash_attention
            seg = doc_ids_cur.to(torch.float32)
            out = flash_attention(q, k_rep, v_rep, causal=True, q_segment_ids=seg, kv_segment_ids=seg,
                                  sm_scale=1.0 / math.sqrt(self.head_dim))
            out = out.transpose(1, 2).contiguous().view(b, t_new, d)
            return self.o_proj(out)

        if block_mask is not None:  # training full-sequence path: doc-causal FlexAttention (skips empty blocks)
            out = flex_attention(q, k_rep, v_rep, block_mask=block_mask)
            out = out.transpose(1, 2).contiguous().view(b, t_new, d)
            return self.o_proj(out)

        if attn_mask is None:
            d_all = doc_ids_all if doc_ids_all is not None else doc_ids_cur
            t_tot = d_all.shape[1]
            same_doc = doc_ids_cur.unsqueeze(-1) == d_all.unsqueeze(1)  # [B, T_new, T_tot]
            if kv_cache is None or t_new == t_tot:
                tril = torch.ones((t_new, t_tot), dtype=torch.bool, device=x.device).tril()
                attn_mask = (same_doc & tril.unsqueeze(0)).unsqueeze(1)
            else:
                # Decode path (t_new == 1): all cached positions strictly precede t_new.
                attn_mask = same_doc.unsqueeze(1)

        out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(b, t_new, d)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    """Gated feed-forward block using SiLU activation."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class ReLU2MLP(nn.Module):
    """relu(x)^2 MLP (modded-nanogpt); hidden 1.5 x d_ff keeps the SwiGLU parameter count."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        hid = int(round(1.5 * cfg.d_ff))
        self.w_up = nn.Linear(cfg.d_model, hid, bias=False)
        self.w_down = nn.Linear(hid, cfg.d_model, bias=False)

    fp16_safe = False  # set for the TPU-trained no-table baseline: its relu^2 MLP outputs reach ~1.2e5 > fp16 max

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fp16_safe and torch.is_autocast_enabled(x.device.type) and                 torch.get_autocast_dtype(x.device.type) == torch.float16:
            h = F.relu(self.w_up(x)).float().square()
            with torch.autocast(x.device.type, enabled=False):
                return self.w_down(h)  # fp32 down-projection (module call keeps forward hooks, e.g. LoRA)
        return self.w_down(F.relu(self.w_up(x)).square())


class TransformerBlock(nn.Module):
    """Pre-norm GQA + QK-Norm + SwiGLU (or relu^2) decoder block."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        if cfg.mlp_act == "swiglu":
            self.mlp = SwiGLU(cfg)
        elif cfg.mlp_act == "relu2":
            self.mlp = ReLU2MLP(cfg)
        else:
            raise ValueError(f"unknown mlp_act {cfg.mlp_act!r}")

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        doc_ids_cur: torch.Tensor,
        doc_ids_all: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        layer_idx: int = 0,
        block_mask=None,
        ve: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.norm1(x),
            cos,
            sin,
            doc_ids_cur=doc_ids_cur,
            doc_ids_all=doc_ids_all,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            layer_idx=layer_idx,
            block_mask=block_mask,
            ve=ve,
        )
        x = x + self.mlp(self.norm2(x))
        return x


class EngramMemoryBlock(nn.Module):
    """Mid-layer multi-stream sparse-memory fusion with cosine gate & doc-isolated conv.

    Missed streams contribute an exact zero vector (preserving 0.00% drift on unrelated
    prompts when ``wsp_kb`` rules are hot-swapped).
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        n_streams = len(ENGRAM_STREAMS)
        if cfg.d_model % n_streams != 0:
            raise ValueError("d_model must be divisible by 4 for Engram stream projections.")
        d_stream = cfg.d_model // n_streams

        self.stream_projs = nn.ModuleList(
            [nn.Linear(cfg.d_model, d_stream, bias=False) for _ in range(n_streams)]
        )
        self.h_norm = RMSNorm(cfg.d_model)
        self.k_norm = RMSNorm(cfg.d_model)
        self.w_k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.conv_w = nn.Parameter(torch.tensor([1.0, 0.2, 0.1, 0.05]).unsqueeze(-1).expand(4, cfg.d_model).clone())
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def _compute_gated_value(
        self,
        h: torch.Tensor,
        cand_toks: list[torch.Tensor],
        cand_scrs: list[torch.Tensor],
        tok_emb_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Build multi-stream cosine-gated value ``gv`` matching ``h [B, T_step, D]``."""
        b, t_step, d = h.shape
        n_pos = b * t_step
        emb_dtype = h.dtype
        proj_parts: list[torch.Tensor] = []

        for m, ch_idxs in enumerate(ENGRAM_STREAMS):
            tok_cat = torch.cat([cand_toks[i].reshape(n_pos, -1) for i in ch_idxs], dim=-1)
            scr_cat = torch.cat([cand_scrs[i].reshape(n_pos, -1) for i in ch_idxs], dim=-1)
            scr_clean = torch.where(tok_cat >= 0, scr_cat, 0.0)
            top_s, top_i = torch.topk(scr_clean, k=2, dim=-1)
            top_tok = tok_cat.gather(1, top_i)

            valid = (top_s > 0.0) & (top_tok >= 0)
            w_raw = torch.where(valid, top_s, 0.0)
            w_sum = w_raw.sum(dim=-1, keepdim=True)
            w_norm = torch.where(w_sum > 0.0, w_raw / w_sum.clamp(min=1e-6), 0.0)

            embs = F.embedding(top_tok.clamp(min=0, max=tok_emb_weight.shape[0] - 1), tok_emb_weight)
            s_m = (w_norm.unsqueeze(-1).to(embs.dtype) * embs).sum(dim=1).view(b, t_step, d).to(emb_dtype)
            proj_parts.append(self.stream_projs[m](s_m))

        mem = torch.cat(proj_parts, dim=-1)
        k_m = self.w_k(mem)
        v_m = self.w_v(mem)
        score = (self.h_norm(h).to(torch.float32) * self.k_norm(k_m).to(torch.float32)).sum(dim=-1, keepdim=True)
        alpha = torch.sigmoid(score / math.sqrt(float(self.d_model))).to(v_m.dtype)
        return alpha * v_m

    def forward(
        self,
        h: torch.Tensor,
        doc_ids: torch.Tensor,
        cand_toks: list[torch.Tensor],
        cand_scrs: list[torch.Tensor],
        tok_emb_weight: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        """Apply mid-layer Engram residual; supports both parallel [B, T] and cached decode [B, 1]."""
        gv = self._compute_gated_value(h, cand_toks, cand_scrs, tok_emb_weight)  # [B, T_step, D]
        b, t_step, d = gv.shape
        cw = self.conv_w.to(gv.dtype)

        if kv_cache is not None and t_step == 1 and kv_cache.engram_hist is not None:
            hist = kv_cache.engram_hist  # [B, 3, D] ([gv_{t-3}, gv_{t-2}, gv_{t-1}])
            h_doc = kv_cache.engram_doc_hist  # [B, 3]
            d_cur = doc_ids[:, -1]
            conv_out = gv[:, 0] * cw[0]
            for lag in (1, 2, 3):
                idx = 3 - lag
                same = (h_doc[:, idx] == d_cur).unsqueeze(-1)
                conv_out = conv_out + torch.where(same, hist[:, idx] * cw[lag], 0.0)
            conv_out = conv_out.unsqueeze(1)
            kv_cache.engram_hist = torch.cat([hist[:, 1:], gv], dim=1)
            kv_cache.engram_doc_hist = torch.cat([h_doc[:, 1:], doc_ids[:, -1:]], dim=1)
            return h + self.out_proj(conv_out)

        # Full sequence / prefill path: exact functional causal 4-tap depthwise conv masked across <|eos|>.
        conv_out = gv * cw[0].view(1, 1, d)
        for lag in (1, 2, 3):
            if t_step > lag:
                same = F.pad(doc_ids[:, lag:] == doc_ids[:, :-lag], (lag, 0), value=False).unsqueeze(-1)
                shifted = F.pad(gv[:, :-lag], (0, 0, lag, 0))
                conv_out = conv_out + torch.where(same, shifted * cw[lag].view(1, 1, d), 0.0)

        if kv_cache is not None:
            if t_step >= 3:
                kv_cache.engram_hist = gv[:, -3:]
                kv_cache.engram_doc_hist = doc_ids[:, -3:]
            else:
                pad_n = 3 - t_step
                z_gv = torch.zeros((b, pad_n, d), dtype=gv.dtype, device=gv.device)
                m_doc = torch.full((b, pad_n), -1, dtype=doc_ids.dtype, device=doc_ids.device)
                kv_cache.engram_hist = torch.cat([z_gv, gv], dim=1)
                kv_cache.engram_doc_hist = torch.cat([m_doc, doc_ids], dim=1)

        return h + self.out_proj(conv_out)


class HybridFineWebLM(nn.Module):
    """Autoregressive Hybrid Sparse-Table + Continuous Transformer Language Model v2."""

    edit_overlay = None  # optional runtime fact-edit overlay (edit_overlay.EditOverlay); output logits only
    _ovl_off = 0

    def __init__(self, cfg: ModelConfig, tables: SparseTableBankFW) -> None:
        super().__init__()
        self.cfg = cfg
        self.tables = tables  # None when cfg.no_tables
        if tables is None and not cfg.no_tables:
            raise ValueError("tables=None needs cfg.no_tables=True")

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        kv_dim = cfg.n_kv_heads * (cfg.d_model // cfg.n_heads)
        self.value_embeds = (
            nn.ModuleList([nn.Embedding(cfg.vocab_size, kv_dim) for _ in range(cfg.value_embeds)])
            if cfg.value_embeds > 0 else None
        )
        self.skip_weights = nn.Parameter(torch.ones(cfg.n_layers // 2)) if cfg.unet_skips else None
        self.engram = None if cfg.no_tables else EngramMemoryBlock(cfg)
        if cfg.no_tables:
            for m in self.blocks.modules():
                if isinstance(m, ReLU2MLP):
                    m.fp16_safe = True
        self.norm_f = RMSNorm(cfg.d_model)

        gate_in = cfg.d_model + NUM_CHANNELS
        gate_hid = max(64, cfg.d_model // 3)
        self.gate_mlp = None if cfg.no_tables else nn.Sequential(
            nn.Linear(gate_in, gate_hid),
            nn.SiLU(),
            nn.Linear(gate_hid, NUM_CHANNELS),
        )

        head_dim = cfg.d_model // cfg.n_heads
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        pos = torch.arange(cfg.max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("rope_cos", torch.cos(freqs).view(1, 1, cfg.max_seq_len, head_dim // 2), persistent=False)
        self.register_buffer("rope_sin", torch.sin(freqs).view(1, 1, cfg.max_seq_len, head_dim // 2), persistent=False)

        self._init_weights()
        # Optional torch.compile'd block forwards, used only for training-mode full-sequence passes
        # (eval, prefill and KV-cache decode keep the eager path, so no recompiles per decode length).
        self._train_block_fns: list | None = None
        self._train_engram_fn = None
        self._train_chunk_ce_fn = None
        self._train_flex = False

    def enable_train_compile(self, mode: str = "blocks", attn: str = "sdpa") -> None:
        """Training-only fast paths (eval, prefill and KV-cache decode always stay eager + SDPA).

        ``mode``: ``"none"``, ``"blocks"`` (each TransformerBlock), or ``"all"`` (blocks + Engram + per-chunk
        fuse/gate/CE). ``attn="flex"`` uses doc-causal FlexAttention in training (needs a compiled mode).
        Env ``WFW_COMPILE_BACKEND=eager`` swaps the inductor backend for tracing tests on machines without Triton.
        """
        import os

        if mode not in ("none", "blocks", "all"):
            raise ValueError(f"unknown compile mode {mode!r}")
        if attn not in ("sdpa", "flex"):
            raise ValueError(f"unknown attention {attn!r}")
        if attn == "flex" and (mode == "none" or flex_attention is None):
            raise ValueError("attn='flex' needs torch>=2.5 and a compiled mode (eager flex is a slow reference)")
        backend = os.environ.get("WFW_COMPILE_BACKEND", "inductor")

        def comp(fn):
            return torch.compile(fn, dynamic=False, backend=backend)

        self._train_block_fns = None if mode == "none" else [comp(blk.forward) for blk in self.blocks]
        self._train_engram_fn = comp(self.engram.forward) if (mode == "all" and self.engram is not None) else None
        self._train_chunk_ce_fn = (comp(self._chunk_ce_plain if self.cfg.no_tables else self._chunk_ce)
                                   if mode == "all" else None)
        self._train_flex = attn == "flex"

    def enable_xla_flash(self, on: bool = True) -> None:
        for blk in self.blocks:
            blk.attn.xla_flash = on

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        scale_res = 0.02 / math.sqrt(2 * max(1, self.cfg.n_layers))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.o_proj.weight, mean=0.0, std=scale_res)
            nn.init.normal_(blk.mlp.w_down.weight, mean=0.0, std=scale_res)
            if self.cfg.zero_init_proj:
                nn.init.zeros_(blk.attn.o_proj.weight)
                nn.init.zeros_(blk.mlp.w_down.weight)
        if self.value_embeds is not None:
            for emb in self.value_embeds:
                nn.init.normal_(emb.weight, mean=0.0, std=0.02)
        # Small non-zero residual init preserves step-0 SVD logits while keeping step-1 grads alive.
        if self.engram is not None:
            nn.init.normal_(self.engram.out_proj.weight, mean=0.0, std=0.005)

    @torch.no_grad()
    def init_from_svd(self, svd_emb: np.ndarray | torch.Tensor, scale: float = 0.02) -> None:
        """Initialize tied embeddings via semi-orthogonal projection of SVD vectors."""
        svd_t = torch.as_tensor(svd_emb, dtype=torch.float32, device=self.tok_emb.weight.device)
        if svd_t.shape[0] != self.cfg.vocab_size:
            raise ValueError(f"SVD rows {svd_t.shape[0]} != vocab {self.cfg.vocab_size}")
        svd_std = svd_t.std().clamp(min=1e-6)
        svd_norm = (svd_t / svd_std) * scale
        r_dim = svd_t.shape[1]
        if r_dim >= self.cfg.d_model:
            self.tok_emb.weight.copy_(svd_norm[:, : self.cfg.d_model].to(self.tok_emb.weight.dtype))
            return
        rand_mat = torch.randn(self.cfg.d_model, r_dim, device=svd_t.device)
        q, _ = torch.linalg.qr(rand_mat, mode="reduced")
        proj = svd_norm @ q.t() * math.sqrt(self.cfg.d_model / r_dim)
        proj = proj * (scale / proj.std().clamp(min=1e-6))
        self.tok_emb.weight.copy_(proj.to(self.tok_emb.weight.dtype))

    def _nn_logits(self, h: torch.Tensor) -> torch.Tensor:
        logits = F.linear(h, self.tok_emb.weight)
        cap = float(self.cfg.logit_softcap)
        if cap > 0.0:
            logits = cap * torch.tanh(logits.to(torch.float32) / cap)
        return logits

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _run_backbone_layers(
        self,
        tokens_cur: torch.Tensor,
        cand_toks: list[torch.Tensor],
        cand_scrs: list[torch.Tensor],
        doc_ids_cur: torch.Tensor,
        doc_ids_all: torch.Tensor,
        pos_start: int,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        """Shared transformer + mid-layer Engram execution across parallel and cached modes."""
        t_cur = tokens_cur.shape[1]
        if pos_start + t_cur > self.cfg.max_seq_len:
            raise ValueError(f"Position {pos_start + t_cur} exceeds max_seq_len {self.cfg.max_seq_len}.")

        x = self.tok_emb(tokens_cur.clamp(min=0))
        cos = self.rope_cos[:, :, pos_start : pos_start + t_cur, :]
        sin = self.rope_sin[:, :, pos_start : pos_start + t_cur, :]

        use_compiled = self._train_block_fns is not None and kv_cache is None and self.training
        block_mask = None
        if use_compiled and self._train_flex:
            doc = doc_ids_cur

            def _doc_causal(b, h, q_idx, kv_idx):
                return (doc[b, q_idx] == doc[b, kv_idx]) & (q_idx >= kv_idx)

            block_mask = create_block_mask(_doc_causal, doc.shape[0], None, t_cur, t_cur, device=x.device)

        # Shared document-isolated causal mask for full/prefill paths.
        attn_mask = None
        if block_mask is None and (kv_cache is None or t_cur == doc_ids_all.shape[1]):
            t_tot = doc_ids_all.shape[1]
            same_doc = doc_ids_cur.unsqueeze(-1) == doc_ids_all.unsqueeze(1)
            tril = torch.ones((t_cur, t_tot), dtype=torch.bool, device=x.device).tril()
            attn_mask = (same_doc & tril.unsqueeze(0)).unsqueeze(1)

        engram_at = max(1, min(self.cfg.engram_layer, len(self.blocks)))
        n_layers = len(self.blocks)
        ve_by_layer: dict[int, torch.Tensor] = {}
        if self.value_embeds is not None:
            tok_c = tokens_cur.clamp(min=0)
            n_ve = len(self.value_embeds)
            for j, emb in enumerate(self.value_embeds):
                e = emb(tok_c)
                ve_by_layer[j] = e
                ve_by_layer[n_layers - n_ve + j] = e
        half = n_layers // 2
        skips: list[torch.Tensor] = []
        for idx, blk in enumerate(self.blocks):
            if self.skip_weights is not None and idx >= n_layers - half:
                x = x + self.skip_weights[n_layers - 1 - idx].to(x.dtype) * skips[n_layers - 1 - idx]
            blk_fn = self._train_block_fns[idx] if use_compiled else blk
            x = blk_fn(
                x,
                cos,
                sin,
                doc_ids_cur=doc_ids_cur,
                doc_ids_all=doc_ids_all,
                attn_mask=attn_mask,
                kv_cache=kv_cache,
                layer_idx=idx,
                block_mask=block_mask,
                ve=ve_by_layer.get(idx),
            )
            if self.skip_weights is not None and idx < half:
                skips.append(x)
            if idx + 1 == engram_at and self.engram is not None:
                engram_fn = self._train_engram_fn if (use_compiled and self._train_engram_fn is not None) else self.engram
                x = engram_fn(
                    x,
                    doc_ids=doc_ids_cur,
                    cand_toks=cand_toks,
                    cand_scrs=cand_scrs,
                    tok_emb_weight=self.tok_emb.weight,
                    kv_cache=kv_cache,
                )

        return self.norm_f(x)

    def compute_gates(self, h_flat: torch.Tensor, hit_flags: torch.Tensor) -> torch.Tensor:
        """Compute bounded, collapse-resistant gates ``[N, NUM_CHANNELS]``."""
        g_in = torch.cat([h_flat.to(torch.float32), hit_flags.to(torch.float32)], dim=-1)
        mlp_dtype = self.gate_mlp[0].weight.dtype
        raw = self.gate_mlp(g_in.to(mlp_dtype)).to(torch.float32)

        gates = F.softplus(raw)
        phr_col = (0.15 + F.softplus(raw[:, IDX_WSP_PHRASE])) * hit_flags[:, IDX_WSP_PHRASE]
        fct_col = (0.25 + F.softplus(raw[:, IDX_WSP_FACT])) * hit_flags[:, IDX_WSP_FACT]
        rep_col = -F.softplus(raw[:, IDX_DYN_REP] - 1.5)

        gates = gates.clone()
        gates[:, IDX_WSP_PHRASE] = phr_col
        gates[:, IDX_WSP_FACT] = fct_col
        gates[:, IDX_DYN_REP] = rep_col

        if self.training and self.cfg.chan_dropout > 0.0:
            p = float(self.cfg.chan_dropout)
            keep = (torch.rand_like(gates) >= p).to(torch.float32)
            keep[:, IDX_WSP_PHRASE] = 1.0
            keep[:, IDX_WSP_FACT] = 1.0
            scale = torch.where(keep > 0, 1.0 / (1.0 - p), 0.0)
            scale[:, IDX_WSP_PHRASE] = 1.0
            scale[:, IDX_WSP_FACT] = 1.0
            gates = gates * keep * scale
        return gates

    def forward_backbone_with_lookup(
        self,
        tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
        """Single-shot table lookup + backbone + mid-layer Engram helper shared by train & eval."""
        bsz, seq_len = tokens.shape
        doc_ids = compute_doc_ids(tokens, self.cfg.eos_id)
        if self.cfg.no_tables:
            hidden = self._run_backbone_layers(tokens, [], [], doc_ids_cur=doc_ids, doc_ids_all=doc_ids, pos_start=0)
            if self.edit_overlay is not None:
                self.edit_overlay.begin_full(tokens, hidden.detach())
            return hidden, None, None, None
        with torch.no_grad():
            cand_toks, cand_scrs, _, hit_flags = self.tables.lookup_chunk(tokens, 0, seq_len)
        hidden = self._run_backbone_layers(
            tokens, cand_toks, cand_scrs, doc_ids_cur=doc_ids, doc_ids_all=doc_ids, pos_start=0
        )
        if self.edit_overlay is not None:
            self.edit_overlay.begin_full(tokens, hidden.detach())
        toks_3d = [t.view(bsz, seq_len, -1) for t in cand_toks]
        scrs_3d = [s.view(bsz, seq_len, -1) for s in cand_scrs]
        hits_3d = hit_flags.view(bsz, seq_len, NUM_CHANNELS)
        return hidden, toks_3d, scrs_3d, hits_3d

    def fuse_slice(
        self,
        hidden: torch.Tensor,
        toks_3d: list[torch.Tensor],
        scrs_3d: list[torch.Tensor],
        hits_3d: torch.Tensor,
        t0: int,
        t1: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute fused float32 logits ``[B*(t1-t0), V]`` and gates for chunk ``[t0:t1]``."""
        bsz = hidden.shape[0]
        n_pos = bsz * (t1 - t0)
        h_c = hidden[:, t0:t1, :].reshape(n_pos, self.cfg.d_model)
        nn_logits = self._nn_logits(h_c)
        if self.cfg.no_tables:
            logits = nn_logits.to(torch.float32)
            if self.edit_overlay is not None:
                off = self._ovl_off
                logits = self.edit_overlay.apply_slice(logits, bsz, t0 + off, t1 + off)
            return logits, None
        hits_c = hits_3d[:, t0:t1, :].reshape(n_pos, NUM_CHANNELS)
        toks_c = [t[:, t0:t1, :].reshape(n_pos, -1) for t in toks_3d]
        scrs_c = [s[:, t0:t1, :].reshape(n_pos, -1) for s in scrs_3d]
        gates = self.compute_gates(h_c, hits_c)
        fused = self.tables.fuse_chunk(nn_logits, gates, toks_c, scrs_c)
        if self.edit_overlay is not None:  # _ovl_off: absolute offset when called on a pre-sliced chunk (_chunk_ce)
            off = self._ovl_off
            fused = self.edit_overlay.apply_slice(fused, bsz, t0 + off, t1 + off)
        return fused, gates

    def _chunk_ce(
        self,
        h_c: torch.Tensor,
        toks_c: list[torch.Tensor],
        scrs_c: list[torch.Tensor],
        hits_c: torch.Tensor,
        tgt_c: torch.Tensor,
    ) -> torch.Tensor:
        """Summed CE of one time chunk (``[B, t, *]`` slices): same math as ``fuse_slice`` + CE."""
        logits_c, _ = self.fuse_slice(h_c, toks_c, scrs_c, hits_c, 0, h_c.shape[1])
        tgt = tgt_c.reshape(-1).to(torch.int64)
        tgt = torch.where(tgt >= 0, tgt, -100)
        return F.cross_entropy(logits_c, tgt, ignore_index=-100, reduction="sum")

    def _chunk_ce_plain(self, h_c: torch.Tensor, tgt_c: torch.Tensor) -> torch.Tensor:
        """no_tables: summed CE of one time chunk from the NN logits alone."""
        logits_c = self._nn_logits(h_c.reshape(-1, self.cfg.d_model)).to(torch.float32)
        if self.edit_overlay is not None:  # never set during pretraining
            logits_c = self.edit_overlay.apply_slice(logits_c, h_c.shape[0], self._ovl_off, self._ovl_off + h_c.shape[1])
        tgt = tgt_c.reshape(-1).to(torch.int64)
        tgt = torch.where(tgt >= 0, tgt, -100)
        return F.cross_entropy(logits_c, tgt, ignore_index=-100, reduction="sum")

    def forward(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor | None = None,
        chunk_t: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """Forward pass: ``(mean_ce_loss, valid_tokens)`` if ``targets`` given, else full logits."""
        hidden, toks_3d, scrs_3d, hits_3d = self.forward_backbone_with_lookup(tokens)
        bsz, seq_len, _ = hidden.shape
        ct_step = int(chunk_t or self.cfg.chunk_t)

        if targets is None:
            chunks = [
                self.fuse_slice(hidden, toks_3d, scrs_3d, hits_3d, t0, min(seq_len, t0 + ct_step))[0].view(
                    bsz, min(seq_len, t0 + ct_step) - t0, self.cfg.vocab_size
                )
                for t0 in range(0, seq_len, ct_step)
            ]
            return torch.cat(chunks, dim=1)

        use_fn = self._train_chunk_ce_fn is not None and self.training
        loss_sum = hidden.new_zeros((), dtype=torch.float32)
        if self.cfg.no_tables:
            chunk_fn = self._train_chunk_ce_fn if use_fn else self._chunk_ce_plain
            try:
                for t0 in range(0, seq_len, ct_step):
                    t1 = min(seq_len, t0 + ct_step)
                    self._ovl_off = t0
                    loss_sum = loss_sum + chunk_fn(hidden[:, t0:t1, :], targets[:, t0:t1])
            finally:
                self._ovl_off = 0
            valid_total = (targets >= 0).sum()
            return loss_sum / valid_total.clamp(min=1).to(torch.float32), valid_total
        chunk_fn = self._train_chunk_ce_fn if use_fn else self._chunk_ce
        try:
            for t0 in range(0, seq_len, ct_step):
                t1 = min(seq_len, t0 + ct_step)
                self._ovl_off = t0
                loss_sum = loss_sum + chunk_fn(
                    hidden[:, t0:t1, :],
                    [t[:, t0:t1, :] for t in toks_3d],
                    [sc[:, t0:t1, :] for sc in scrs_3d],
                    hits_3d[:, t0:t1, :],
                    targets[:, t0:t1],
                )
        finally:
            self._ovl_off = 0
        valid_total = (targets >= 0).sum()
        mean_loss = loss_sum / valid_total.clamp(min=1).to(torch.float32)
        return mean_loss, valid_total

    # ------------------------------------------------------------------
    # True KV-Cached Inference (prefill + O(1) decode_step)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def prefill(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, KVCache]:
        """Prefill prompt ``[B, T]`` -> ``(last_logits [B, V], last_gates [B, C], kv_cache)``."""
        if tokens.shape[1] > self.cfg.max_seq_len:
            tokens = tokens[:, -self.cfg.max_seq_len :]
        _, seq_len = tokens.shape
        doc_ids = compute_doc_ids(tokens, self.cfg.eos_id)
        kv_cache = KVCache.empty(len(self.blocks))
        kv_cache.doc_ids = doc_ids
        kv_cache.seq_len = seq_len
        if self.cfg.no_tables:
            hidden = self._run_backbone_layers(tokens, [], [], doc_ids_cur=doc_ids, doc_ids_all=doc_ids, pos_start=0,
                                               kv_cache=kv_cache)
            logits = self._nn_logits(hidden[:, -1, :]).to(torch.float32)
            if self.edit_overlay is not None:
                logits = self.edit_overlay.prefill(tokens, hidden, logits)
            return logits, None, kv_cache
        cand_toks, cand_scrs, _, hit_flags = self.tables.lookup_chunk(tokens, 0, seq_len)

        hidden = self._run_backbone_layers(
            tokens, cand_toks, cand_scrs, doc_ids_cur=doc_ids, doc_ids_all=doc_ids, pos_start=0, kv_cache=kv_cache
        )
        bsz = tokens.shape[0]
        h_last = hidden[:, -1, :]
        nn_logits = self._nn_logits(h_last)
        hits_last = hit_flags.view(bsz, seq_len, NUM_CHANNELS)[:, -1, :]
        toks_last = [t.view(bsz, seq_len, -1)[:, -1, :] for t in cand_toks]
        scrs_last = [s.view(bsz, seq_len, -1)[:, -1, :] for s in cand_scrs]
        gates = self.compute_gates(h_last, hits_last)
        logits = self.tables.fuse_chunk(nn_logits, gates, toks_last, scrs_last)
        if self.edit_overlay is not None:
            logits = self.edit_overlay.prefill(tokens, hidden, logits)
        return logits, gates, kv_cache

    @torch.no_grad()
    def decode_step(
        self,
        next_tok_1d: torch.Tensor,
        full_ctx_tokens: torch.Tensor,
        kv_cache: KVCache,
    ) -> tuple[torch.Tensor, torch.Tensor, KVCache]:
        """Advance generation by 1 token via KV-cache & single-step O(1) table lookup."""
        if kv_cache.seq_len >= self.cfg.max_seq_len or kv_cache.doc_ids is None:
            # Sliding-window overflow fallback: re-prefill latest window cleanly.
            return self.prefill(full_ctx_tokens[:, -self.cfg.max_seq_len :])

        bsz, seq_len = full_ctx_tokens.shape
        tok_cur = next_tok_1d.view(bsz, 1)
        pos_start = kv_cache.seq_len

        # Maintain exact global cumulative doc_id consistency across prefill + decode steps.
        prev_last_doc = kv_cache.doc_ids[:, -1:]
        inc = ((tok_cur == self.cfg.eos_id) | (tok_cur < 0)).to(torch.int32)
        doc_cur = prev_last_doc + inc
        doc_all = torch.cat([kv_cache.doc_ids, doc_cur], dim=1)
        kv_cache.doc_ids = doc_all
        kv_cache.seq_len = pos_start + 1

        if self.cfg.no_tables:
            hidden = self._run_backbone_layers(tok_cur, [], [], doc_ids_cur=doc_cur, doc_ids_all=doc_all,
                                               pos_start=pos_start, kv_cache=kv_cache)
            logits = self._nn_logits(hidden[:, 0, :]).to(torch.float32)
            if self.edit_overlay is not None:
                logits = self.edit_overlay.decode(full_ctx_tokens, hidden[:, 0, :], logits)
            return logits, None, kv_cache
        cand_toks, cand_scrs, _, hit_flags = self.tables.lookup_chunk(full_ctx_tokens, seq_len - 1, seq_len)
        hidden = self._run_backbone_layers(
            tok_cur,
            cand_toks,
            cand_scrs,
            doc_ids_cur=doc_cur,
            doc_ids_all=doc_all,
            pos_start=pos_start,
            kv_cache=kv_cache,
        )
        h_last = hidden[:, 0, :]
        nn_logits = self._nn_logits(h_last)
        gates = self.compute_gates(h_last, hit_flags)
        logits = self.tables.fuse_chunk(nn_logits, gates, cand_toks, cand_scrs)
        if self.edit_overlay is not None:
            logits = self.edit_overlay.decode(full_ctx_tokens, h_last, logits)
        return logits, gates, kv_cache

    @torch.no_grad()
    def forward_last_step(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return final-step ``(logits [B, V], gates [B, NUM_CHANNELS])``."""
        logits, gates, _ = self.prefill(tokens)
        return logits, gates

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 48,
        temperature: float = 0.0,
        top_k: int = 40,
        stop_on_eos: bool = True,
    ) -> torch.Tensor:
        """Autoregressive KV-cached generation up to ``max_new_tokens``."""
        was_training = self.training
        self.eval()
        out = prompt_ids.clone()
        eos = int(self.cfg.eos_id)
        logits, _, kv_cache = self.prefill(out)

        for step_i in range(max_new_tokens):
            if step_i > 0:
                logits, _, kv_cache = self.decode_step(out[:, -1], out, kv_cache)

            if temperature <= 0.0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                scaled = logits / max(1e-5, float(temperature))
                if top_k > 0 and top_k < scaled.shape[-1]:
                    vals, _ = torch.topk(scaled, k=top_k, dim=-1)
                    scaled = torch.where(scaled < vals[:, -1:], -float("inf"), scaled)
                probs = F.softmax(scaled, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)

            out = torch.cat([out, nxt], dim=1)
            if stop_on_eos and out.shape[0] == 1 and int(nxt.item()) == eos:
                break

        if was_training:
            self.train()
        return out

    @torch.no_grad()
    def trace_next(self, prompt_ids_1d: torch.Tensor, top_k: int = 5) -> dict[str, object]:
        """Return top next-token predictions plus per-channel sparse contribution breakdown."""
        was_training = self.training
        self.eval()
        tokens = prompt_ids_1d.unsqueeze(0)[:, -self.cfg.max_seq_len :]
        logits, gates = self.forward_last_step(tokens)
        probs = F.softmax(logits[0], dim=-1)
        top_p, top_i = torch.topk(probs, k=top_k)
        chan_trace = self.tables.trace_step(tokens, gates[0])
        if was_training:
            self.train()
        return {
            "top_tokens": [(int(i), float(p)) for i, p in zip(top_i.tolist(), top_p.tolist())],
            "gates": gates[0].tolist(),
            "channels": chan_trace,
        }
