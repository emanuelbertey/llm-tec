"""DDP streaming trainer, Stage 1-4 evaluator, and throughput benchmark for HybridFineWebLM.

Single GPU, multi-GPU DDP (`torchrun --nproc_per_node=N`) or TPU (`--device xla`):
  - Single-shot 18-channel sparse lookup + time-chunked float32 CE (chunk_t=64).
  - Mixed precision: native bf16 on Ampere+ (no GradScaler, ``step_no_scaler``), fp16 + GradScaler on T4.
  - Zero-leakage training data: FineWeb-Edu sample/100BT Parquet shards from ``split_meta['train_start_shard']``
    (shard 42) on, val/test docs excluded by SHA-256, resumable at (shard_idx, row) (see data_fw.py).
  - Rank-0 broadcast control flags prevent DDP deadlocks around eval & max-hours exit.
  - Evaluates exact byte-parity BPB and Qwen-equivalent PPL against ``Qwen/Qwen3.5-0.8B``,
    Stage 3 30-fact zero-retraining WSP injection/paraphrase/locality/deletion, and Stage 4 samples.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from tokenizers import Tokenizer

from data_fw import build_train_loader, key_to_pos, pos_to_key
from eval_common import (
    GEN_PROMPTS,
    compute_bpb_metrics,
    find_artifact,
    load_jsonl_docs,
    pack_eval_blocks,
)
from kb_fw import compile_kb_rules
from model_fw import HybridFineWebLM, ModelConfig
from optim_fw import HybridMuonAdamW, decay_shape, wsd_lr_mult
from sparse_engine import CHANNEL_NAMES, NUM_CHANNELS, SparseTableBankFW


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------

def _init_ddp() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
        dev = torch.device(f"cuda:{local_rank}")
    else:
        rank, world_size, local_rank = 0, 1, 0
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return rank, world_size, local_rank, dev


def _autocast(dev: torch.device, amp_dtype: torch.dtype):
    """Mixed precision context: CUDA autocast (bf16/fp16), XLA/TPU autocast (bf16), none on CPU."""
    if dev.type == "cuda":
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    if dev.type == "xla":
        return torch.autocast("xla", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _mark_step(dev: torch.device) -> None:
    """XLA: cut and run the lazily traced graph (no-op elsewhere)."""
    if dev.type == "xla":
        import torch_xla.core.xla_model as xm
        xm.mark_step()


def _to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


def _is_main(rank: int) -> bool:
    return rank == 0


def _broadcast_int(val: int, src: int, dev: torch.device, world_size: int) -> int:
    if world_size == 1:
        return val
    t = torch.tensor([val], dtype=torch.int64, device=dev)
    dist.broadcast(t, src=src)
    return int(t.item())


# ---------------------------------------------------------------------------
# Shared Evaluation, Stage 3 Hot-Swap, & Stage 4 Generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_split_ddp(
    model: HybridFineWebLM,
    tokenizer: Tokenizer,
    docs: list[str],
    dev: torch.device,
    rank: int,
    world_size: int,
    seq_len: int = 512,
    batch_size: int = 16,
    qwen_tokens: int | None = None,
    amp_dtype: torch.dtype = torch.float16,
) -> tuple[dict[str, float | int], list[float]]:
    """Sharded exact BPB, Qwen-equiv PPL, and mean per-channel gate activations."""
    was_training = model.training
    model.eval()

    encode_fn = lambda s: tokenizer.encode(s).ids
    blocks, total_bytes, n_valid = pack_eval_blocks(docs, encode_fn, eos_id=0, seq_len=seq_len)
    n_blocks = blocks.shape[0]

    # Shard blocks cleanly across DDP ranks for 2x faster eval.
    my_blocks = blocks[rank::world_size]
    my_t = torch.from_numpy(my_blocks)

    acc_dev = torch.device("cpu") if dev.type == "xla" else dev
    nll_sum = torch.zeros((), dtype=torch.float64, device=acc_dev)
    nll_host = 0.0
    gate_sum = torch.zeros(NUM_CHANNELS, dtype=torch.float64, device=acc_dev)
    gate_cnt = torch.zeros((), dtype=torch.float64, device=acc_dev)

    for i in range(0, my_t.shape[0], batch_size):
        blk = my_t[i : i + batch_size].to(dev, dtype=torch.int64)
        x = blk[:, :-1]
        y = blk[:, 1:]
        with _autocast(dev, amp_dtype):
            hidden, toks_3d, scrs_3d, hits_3d = model.forward_backbone_with_lookup(x)

        slen = hidden.shape[1]
        ct_step = model.cfg.chunk_t
        for t0 in range(0, slen, ct_step):
            t1 = min(slen, t0 + ct_step)
            fused, gates = model.fuse_slice(hidden, toks_3d, scrs_3d, hits_3d, t0, t1)

            tgt = y[:, t0:t1].reshape(-1)
            valid = tgt >= 0
            tgt_m = torch.where(valid, tgt, -100)
            ce = F.cross_entropy(fused, tgt_m, ignore_index=-100, reduction="sum")
            if dev.type == "xla":  # TPU has no native float64: sum in fp32 per batch, accumulate on the host
                batch_nll = ce if t0 == 0 else batch_nll + ce
            else:
                nll_sum += ce.to(torch.float64)
            if gates is not None and bool(valid.any()):
                gate_sum += gates[valid].sum(dim=0).to(torch.float64)
                gate_cnt += valid.sum().to(torch.float64)

        if dev.type == "xla":
            _mark_step(dev)
            nll_host += float(batch_nll.item())

    if dev.type == "xla":
        nll_sum = torch.tensor(nll_host, dtype=torch.float64)
        gate_sum, gate_cnt = gate_sum.cpu(), gate_cnt.cpu()
    if world_size > 1:
        dist.all_reduce(nll_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(gate_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(gate_cnt, op=dist.ReduceOp.SUM)

    mean_gates = (gate_sum / gate_cnt.clamp(min=1.0)).cpu().tolist()
    metrics = compute_bpb_metrics(float(nll_sum.item()), total_bytes, n_valid, qwen_eval_tokens=qwen_tokens)
    if was_training:
        model.train()
    return metrics, mean_gates


@torch.no_grad()
def run_stage3_edits(
    model: HybridFineWebLM,
    tokenizer: Tokenizer,
    test_docs: list[str],
    edits_path: Path,
    specs_path: Path,
    dev: torch.device,
) -> dict[str, object]:
    """Verify zero-retraining 30-fact WSP injection, paraphrase hit rate, locality & delete."""
    model.eval()
    edit_lines = edits_path.read_text(encoding="utf-8").splitlines()
    specs = json.loads(specs_path.read_text(encoding="utf-8"))
    encode_fn = lambda s: tokenizer.encode(s).ids

    # Snapshot unrelated test argmax on first 400 test prefixes of length <= 32 tokens.
    unrel_seqs: list[list[int]] = []
    for d in test_docs[:400]:
        ids = encode_fn(d)[:32]
        if len(ids) >= 8:
            unrel_seqs.append([0] + ids[:-1])

    def _batch_argmax(seqs: list[list[int]]) -> list[int]:
        preds = []
        for s in seqs:
            inp = torch.tensor([s], dtype=torch.long, device=dev)
            logits, _ = model.forward_last_step(inp)
            preds.append(int(logits[0].argmax().item()))
        return preds

    unrel_before = _batch_argmax(unrel_seqs)

    def _eval_specs() -> dict[str, object]:
        canon_hits, para_hits, para_tot = 0, 0, 0
        details = []
        for sp in specs:
            tgt_ids = encode_fn(" " + sp["target"])
            if not tgt_ids:
                continue
            exp_first = tgt_ids[0]
            # Canonical generation check
            p_ids = encode_fn(sp["canonical_prompt"])
            inp = torch.tensor([p_ids], dtype=torch.long, device=dev)
            gen = model.generate(inp, max_new_tokens=len(tgt_ids), temperature=0.0, stop_on_eos=False)
            emitted = gen[0, len(p_ids) :].tolist()
            c_ok = (emitted == tgt_ids) or (emitted[:1] == [exp_first])
            if c_ok:
                canon_hits += 1
            # Paraphrase first-token / trace check (via PAIR concept triggers)
            p_hit_item = 0
            for para in sp["paraphrases"]:
                para_tot += 1
                pids = encode_fn(para)
                pinp = torch.tensor([pids], dtype=torch.long, device=dev)
                logits, _ = model.forward_last_step(pinp)
                top1 = int(logits[0].argmax().item())
                if top1 == exp_first:
                    para_hits += 1
                    p_hit_item += 1
            details.append({
                "subject": sp["subject"],
                "target": sp["target"],
                "canon_hit": c_ok,
                "para_hits": f"{p_hit_item}/{len(sp['paraphrases'])}",
            })
        n = max(1, len(specs))
        return {
            "canon_acc": round(100.0 * canon_hits / n, 2),
            "canon_hits": f"{canon_hits}/{len(specs)}",
            "para_acc": round(100.0 * para_hits / max(1, para_tot), 2),
            "para_hits": f"{para_hits}/{para_tot}",
            "sample": details[:8],
        }

    pre = _eval_specs()

    # Preserve clean snapshot of wsp buffers so edits remain non-destructive if saved prior.
    con_map = model.tables.concept_of_tok.cpu().numpy()
    rarity_np = model.tables.tok_rarity.cpu().numpy()
    rules = compile_kb_rules(
        edit_lines,
        encode_fn=encode_fn,
        concept_id_of_tok=con_map,
        tok_rarity=rarity_np,
        base_count=5e7,
    )
    t_inj = time.perf_counter()
    inj_res = model.tables.hot_swap_wsp(rules, replace_existing=True)
    inj_ms = round((time.perf_counter() - t_inj) * 1000.0, 2)

    post = _eval_specs()
    unrel_after = _batch_argmax(unrel_seqs)
    drift_cnt = sum(1 for a, b in zip(unrel_before, unrel_after) if a != b)
    drift_pct = round(100.0 * drift_cnt / max(1, len(unrel_before)), 4)

    # 1-line deletion check on counterfactual "France | capital -> Lyon".
    probe_ids = encode_fn("What city is the current French capital of France?")
    probe_inp = torch.tensor([probe_ids], dtype=torch.long, device=dev)
    lyon_tok = encode_fn(" Lyon")[0]

    def _rank_of(tok_id: int) -> int:
        logits, _ = model.forward_last_step(probe_inp)
        order = torch.argsort(logits[0], descending=True)
        pos = (order == tok_id).nonzero(as_tuple=False)
        return int(pos[0].item()) + 1 if pos.numel() > 0 else -1

    rank_before_del = _rank_of(lyon_tok)
    del_rules = compile_kb_rules(
        [
            "DEL_PHRASE: The capital of France is -> Lyon",
            "DEL_PAIR: France | capital -> Lyon",
        ],
        encode_fn=encode_fn,
        concept_id_of_tok=con_map,
        tok_rarity=rarity_np,
    )
    del_res = model.tables.hot_swap_wsp(del_rules, replace_existing=True)
    rank_after_del = _rank_of(lyon_tok)

    return {
        "hot_swap_ms": inj_ms,
        "rules_applied": inj_res,
        "pre_edit": pre,
        "post_edit": post,
        "unrelated_test_prefixes": len(unrel_before),
        "unrelated_argmax_drift_pct": drift_pct,
        "one_line_delete_test": {
            "target": " Lyon",
            "rank_before_delete": rank_before_del,
            "rank_after_delete": rank_after_del,
            "deleted": del_res,
        },
    }


@torch.no_grad()
def run_stage4_generations(
    model: HybridFineWebLM,
    tokenizer: Tokenizer,
    dev: torch.device,
    out_path: Path,
) -> None:
    """Write greedy & sampled completions + per-channel traces to ``generations.txt``."""
    model.eval()
    lines: list[str] = ["=== HybridFineWebLM Stage 4 Sample Generations ==="]
    for prompt in GEN_PROMPTS:
        p_ids = tokenizer.encode(prompt).ids
        inp = torch.tensor([p_ids], dtype=torch.long, device=dev)
        out_g = model.generate(inp, max_new_tokens=64, temperature=0.0)
        out_s = model.generate(inp, max_new_tokens=64, temperature=0.7, top_k=40)
        comp_g = tokenizer.decode(out_g[0, len(p_ids) :].tolist())
        comp_s = tokenizer.decode(out_s[0, len(p_ids) :].tolist())
        trace = model.trace_next(inp[0], top_k=3)
        top_chans = {
            ch: [(tokenizer.decode([tid]), round(val, 2)) for tid, val in pairs]
            for ch, pairs in trace["channels"].items()
        }
        lines.append(f"\n[PROMPT] {prompt}")
        lines.append(f"[GREEDY] {comp_g}")
        lines.append(f"[SAMPLE T=0.7] {comp_s}")
        lines.append(f"[NEXT TRACE] top={[(tokenizer.decode([t]), round(p, 3)) for t, p in trace['top_tokens']]} | chans={top_chans}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Checkpoint save/load (excludes frozen tables.* buffers -> ~280 MB only)
# ---------------------------------------------------------------------------

def _save_checkpoint(
    ckpt_path: Path,
    model: HybridFineWebLM,
    opt: HybridMuonAdamW,
    scaler: torch.amp.GradScaler,
    step: int,
    tokens_seen: int,
    data_pos_key: int,
    best_val_bpb: float,
) -> None:
    model_sd = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("tables.")}
    payload = {
        "step": step,
        "tokens_seen": tokens_seen,
        "data_pos_key": data_pos_key,
        "data_pos": list(key_to_pos(data_pos_key)),
        "best_val_bpb": best_val_bpb,
        "model": model_sd,
        "optimizer": _to_cpu(opt.state_dict()),
        "scaler": scaler.state_dict(),
    }
    tmp_p = ckpt_path.with_suffix(".tmp")
    torch.save(payload, str(tmp_p))
    os.replace(tmp_p, ckpt_path)


def _find_latest_checkpoint(roots: list[Path]) -> Path | None:
    cands: list[tuple[int, Path]] = []
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("checkpoint.pt"):
            try:
                meta = torch.load(str(p), map_location="cpu", weights_only=False)
                cands.append((int(meta.get("tokens_seen", 0)), p))
            except Exception:
                continue
    if not cands:
        return None
    cands.sort(key=lambda x: x[0], reverse=True)
    return cands[0][1]


# ---------------------------------------------------------------------------
# Main trainer & throughput micro-benchmark
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-roots", nargs="+", default=["artifacts", "runs/ckpt"])
    ap.add_argument("--out-dir", default="runs/train")
    ap.add_argument("--ckpt-dir", default="runs/ckpt")
    ap.add_argument("--data-dir", default="data/fw100bt", help="local dir for sample/100BT shards (pre-placed or downloaded)")
    ap.add_argument("--prefetch-shards", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--model-size", choices=["100m", "pilot"], default="100m", help="100m = ModelConfig.scale_100m (Phase 2); pilot = 23.56M Phase 0")
    ap.add_argument("--amp-dtype", choices=["auto", "bf16", "fp16"], default="auto", help="auto = bf16 if the GPU supports it, else fp16+GradScaler")
    ap.add_argument("--compile", choices=["none", "blocks", "all"], default="none",
                    help="training-only torch.compile: blocks, or all = blocks + Engram + per-chunk fuse/CE")
    ap.add_argument("--attn", choices=["sdpa", "flex", "xla_flash"], default="sdpa", help="flex = doc-causal FlexAttention in training (needs --compile)")
    ap.add_argument("--decay-shape", choices=["1-sqrt", "cosine", "linear"], default="1-sqrt")
    ap.add_argument("--min-lr-mult", type=float, default=0.0, help="LR multiplier at the end of the cooldown")
    ap.add_argument("--snapshot-every-tokens", type=int, default=250_000_000, help="weights-only snapshots during the cooldown")
    ap.add_argument("--seed", type=int, default=42, help="model init seed")
    ap.add_argument("--data-min-int-score", type=int, default=0, help=">0: keep only FineWeb-Edu docs with int_score >= this")
    ap.add_argument("--aux-data", nargs="*", default=[], help="name:char_share, e.g. cosmo:0.3 wiki:0.2 (data_fw.AUX_PRESETS)")
    ap.add_argument("--aux-dir", default=None, help="local dir for aux parquet files (default --data-dir)")
    ap.add_argument("--extra-eval", nargs="*", default=[], help="name=docs.jsonl: extra BPB sets evaluated at the end")
    ap.add_argument("--save-decay-ckpt", action="store_true", help="also save ckpt_decay_start.pt when the cooldown begins")
    ap.add_argument("--skip-stages", action="store_true", help="skip Stage 3/4 after the final test eval (ablations)")
    ap.add_argument("--value-embeds", type=int, default=0)
    ap.add_argument("--unet-skips", action="store_true")
    ap.add_argument("--mlp-act", choices=["swiglu", "relu2"], default="swiglu")
    ap.add_argument("--logit-softcap", type=float, default=0.0)
    ap.add_argument("--zero-init-proj", action="store_true")
    ap.add_argument("--embed-lr-mult", type=float, default=1.0)
    ap.add_argument("--weight-avg", choices=["lawa", "none"], default="lawa",
                    help="lawa: at the end, also try averages of the last cooldown snapshots and keep the best on val")
    ap.add_argument("--target-tokens", type=int, default=10_000_000_000)
    ap.add_argument("--eval-every-tokens", type=int, default=200_000_000)
    ap.add_argument("--lr-muon", type=float, default=0.02)
    ap.add_argument("--lr-adam", type=float, default=6e-4)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--decay-frac", type=float, default=0.15)
    ap.add_argument("--cooldown-here", action="store_true")
    ap.add_argument("--session-tokens", type=int, default=2_000_000_000)
    ap.add_argument("--max-hours", type=float, default=10.5)
    ap.add_argument("--bench-only", action="store_true")
    ap.add_argument("--bench-steps", type=int, default=200)
    ap.add_argument("--run-final-eval", action="store_true")
    ap.add_argument("--device", choices=["auto", "xla"], default="auto", help="xla = TPU via torch_xla (PJRT_DEVICE=TPU)")
    ap.add_argument("--no-tables", action="store_true", help="baseline: same backbone without tables/Engram/gates")
    ap.add_argument("--d-ff", type=int, default=0, help=">0 overrides ModelConfig.d_ff (param matching for --no-tables)")
    ap.add_argument("--vocab-size", type=int, default=32768, help="--no-tables only (bpe32k)")
    ap.add_argument("--eos-id", type=int, default=0, help="--no-tables only (<|eos|> = 0 in bpe32k)")
    args = ap.parse_args()

    t_start = time.perf_counter()
    if args.device == "xla":
        import torch_xla
        rank, world_size, local_rank, dev = 0, 1, 0, torch_xla.device()
        if args.compile != "none" or args.attn == "flex":
            print("[train] xla: torch.compile/flex disabled (XLA traces the graph itself)", flush=True)
            args.compile = "none"
            args.attn = "sdpa" if args.attn == "flex" else args.attn
    else:
        rank, world_size, local_rank, dev = _init_ddp()
    if dev.type == "cuda":  # fp32 matmuls (Muon fallback, gates) on TF32 tensor cores
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    if _is_main(rank):
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    roots = [Path(r) for r in args.input_roots]

    svd_path = find_artifact("svd128.npy", roots)
    if args.no_tables:
        bank = None
        vocab_size, eos_id = args.vocab_size, args.eos_id
        args.skip_stages = True  # Stage 3/4 need the WSP tables
    else:
        tables_path = find_artifact("tables_fw.pt", roots)
        if _is_main(rank):
            print(f"[train] rank={rank}/{world_size} loading {tables_path} onto {dev} ...", flush=True)
        bank = SparseTableBankFW.load_tables(tables_path, map_location=dev)
        vocab_size, eos_id = bank.cfg.vocab_size, bank.cfg.eos_id
    if args.model_size == "100m":
        mcfg = ModelConfig.scale_100m(vocab_size=vocab_size, max_seq_len=args.seq_len, eos_id=eos_id)
    else:
        mcfg = ModelConfig(vocab_size=vocab_size, max_seq_len=args.seq_len, chunk_t=64, eos_id=eos_id)
    mcfg.no_tables = bool(args.no_tables)
    if args.d_ff > 0:
        mcfg.d_ff = args.d_ff
    if args.amp_dtype == "auto" and dev.type == "xla":
        use_bf16 = True
    elif args.amp_dtype == "auto":
        use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(dev)[0] >= 8
    else:
        use_bf16 = args.amp_dtype == "bf16"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    mcfg.value_embeds = args.value_embeds
    mcfg.unet_skips = args.unet_skips
    mcfg.mlp_act = args.mlp_act
    mcfg.logit_softcap = args.logit_softcap
    mcfg.zero_init_proj = args.zero_init_proj
    torch.manual_seed(args.seed)
    raw_model = HybridFineWebLM(mcfg, bank).to(dev)
    if args.attn == "xla_flash":
        raw_model.enable_xla_flash(True)
    elif args.compile != "none":
        raw_model.enable_train_compile(args.compile, attn=args.attn)
    if _is_main(rank):
        print(f"[train] model={args.model_size} params={raw_model.num_trainable_params():,} amp={amp_dtype} compile={args.compile} attn={args.attn}", flush=True)

    opt = HybridMuonAdamW(
        raw_model,
        lr_muon=args.lr_muon,
        lr_adam=args.lr_adam,
        ns_dtype=torch.bfloat16 if use_bf16 else None,  # batched bf16 Newton-Schulz on Ampere+, per-matrix fp32 on T4
        fused_adam=dev.type == "cuda",
        embed_lr_mult=args.embed_lr_mult,
    )
    if dev.type == "xla":
        opt.enable_device_lr(dev)
    if _is_main(rank):
        print(f"[train] optimizer param split: {opt.counts}", flush=True)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and not use_bf16))

    def _opt_step() -> bool:
        if scaler.is_enabled():
            opt.step_with_scaler(scaler, max_grad_norm=1.0)
            return True
        return opt.step_no_scaler(max_grad_norm=1.0)

    # Throughput benchmark mode (Kernel 0 Phase 0F).
    if args.bench_only:
        svd = np.load(svd_path)
        raw_model.init_from_svd(svd)
        ddp_model = (
            DDP(raw_model, device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=False)
            if world_size > 1
            else raw_model
        )
        ddp_model.train()

        synth = torch.randint(1, mcfg.vocab_size, (args.batch_size, args.seq_len + 1), device=dev, dtype=torch.int64)
        x, y = synth[:, :-1], synth[:, 1:]

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        # Warmup 10 steps before timing
        for st in range(args.bench_steps + 10):
            if st == 10:
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t_b0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with _autocast(dev, amp_dtype):
                loss, _ = ddp_model(x, targets=y)
            scaler.scale(loss).backward()
            _opt_step()
            _mark_step(dev)
            if st == 9 and dev.type == "xla":
                import torch_xla.core.xla_model as xm
                xm.wait_device_ops()

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        if dev.type == "xla":
            import torch_xla.core.xla_model as xm
            xm.wait_device_ops()
        dt_b = max(1e-6, time.perf_counter() - t_b0)
        tot_tok = args.bench_steps * args.batch_size * args.seq_len * world_size
        peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3) if dev.type == "cuda" else 0.0
        bench = {
            "world_size": world_size,
            "batch_per_gpu": args.batch_size,
            "seq_len": args.seq_len,
            "model_size": args.model_size,
            "amp_dtype": str(amp_dtype),
            "compile": args.compile,
            "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
            "bench_steps": args.bench_steps,
            "trainable_params": raw_model.num_trainable_params(),
            "elapsed_sec": round(dt_b, 2),
            "ms_per_step": round(1000.0 * dt_b / args.bench_steps, 2),
            "tok_per_sec": round(tot_tok / dt_b, 1),
            "peak_vram_gb_per_gpu": round(peak_gb, 2),
        }
        if _is_main(rank):
            (out_dir / "ddp_bench.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
            print(f"[bench] {bench['gpu']} x{world_size}: {bench['tok_per_sec']} tok/s | {bench['ms_per_step']} ms/step | VRAM={bench['peak_vram_gb_per_gpu']} GB", flush=True)
        if world_size > 1:
            dist.destroy_process_group()
        return

    # Full training artifacts discovery.
    tok_path = find_artifact("bpe32k.json", roots)
    val_path = find_artifact("val_docs.jsonl", roots)
    test_path = find_artifact("test_docs.jsonl", roots)
    split_path = find_artifact("split_meta.json", roots)
    edits_path = find_artifact("custom_edits_fw.txt", roots)
    specs_path = find_artifact("custom_edits_spec.json", roots)

    tokenizer = Tokenizer.from_file(str(tok_path))
    val_docs = load_jsonl_docs(val_path)
    test_docs = load_jsonl_docs(test_path)
    split_meta = json.loads(split_path.read_text(encoding="utf-8"))

    qwen_info = None
    try:
        qwen_path = find_artifact("qwen35_baseline.json", roots)
        qwen_info = json.loads(qwen_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        pass
    qwen_val_toks = int(qwen_info["val"]["total_tokens"]) if qwen_info else None
    qwen_test_toks = int(qwen_info["test"]["total_tokens"]) if qwen_info else None

    # Resume checkpoint OR initialize from SVD-128.
    ckpt_found = _find_latest_checkpoint(roots)
    step = 0
    tokens_seen = 0
    best_val_bpb = float("inf")
    start_key = -1  # -1 = first training shard (split_meta["train_start_shard"]), row 0

    if ckpt_found is not None:
        if _is_main(rank):
            print(f"[train] resuming from {ckpt_found} ...", flush=True)
        ckpt = torch.load(str(ckpt_found), map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model"], strict=False)
        opt.load_state_dict(ckpt["optimizer"])
        if dev.type == "xla":
            opt.enable_device_lr(dev)  # load_state_dict restored the saved (CUDA) group settings
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])
        if "data_pos_key" not in ckpt:
            raise RuntimeError("checkpoint has no data_pos_key (pre-100BT checkpoint?)")
        start_key = int(ckpt["data_pos_key"])
        best_val_bpb = float(ckpt.get("best_val_bpb", float("inf")))
        del ckpt
    else:
        svd = np.load(svd_path)
        raw_model.init_from_svd(svd)
        if _is_main(rank):
            print(f"[train] initialized tok_emb from {svd_path} ({raw_model.num_trainable_params():,} params)", flush=True)

    start_key = _broadcast_int(start_key, src=0, dev=dev, world_size=world_size)
    ddp_model = (
        DDP(raw_model, device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=False)
        if world_size > 1
        else raw_model
    )

    tokens_per_step = args.batch_size * args.seq_len * args.grad_accum * world_size
    total_steps = max(1, args.target_tokens // tokens_per_step)
    next_eval_tokens = ((tokens_seen // args.eval_every_tokens) + 1) * args.eval_every_tokens
    max_sec = args.max_hours * 3600.0
    start_tokens = tokens_seen

    def _get_lr_mult(st: int, tok_now: int) -> float:
        if args.cooldown_here and args.session_tokens > 0:
            prog = min(1.0, max(0.0, float(tok_now - start_tokens) / float(args.session_tokens)))
            return args.min_lr_mult + (1.0 - args.min_lr_mult) * decay_shape(prog, args.decay_shape)
        return wsd_lr_mult(st, args.warmup_steps, total_steps, decay_frac=args.decay_frac,
                           min_mult=args.min_lr_mult, shape=args.decay_shape)

    # Cooldown snapshots for checkpoint averaging (weights only, no tables).
    if args.cooldown_here:
        decay_start_tokens = start_tokens
    else:
        decay_steps = max(1, int(round(total_steps * args.decay_frac)))
        decay_start_tokens = max(args.warmup_steps, total_steps - decay_steps) * tokens_per_step
    snap_dir = ckpt_dir / "snaps"
    next_snap_tokens = decay_start_tokens + args.snapshot_every_tokens
    while next_snap_tokens <= tokens_seen:
        next_snap_tokens += args.snapshot_every_tokens

    def _weights_cpu() -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items() if not k.startswith("tables.")}

    # Baseline initial validation checkpoint at step 0 if starting fresh.
    history: list[dict[str, object]] = []
    if step == 0:
        val_m, mean_g = evaluate_split_ddp(
            raw_model, tokenizer, val_docs, dev, rank, world_size, seq_len=args.seq_len, qwen_tokens=qwen_val_toks, amp_dtype=amp_dtype
        )
        best_val_bpb = min(best_val_bpb, float(val_m["bpb"]))
        if _is_main(rank):
            rec = {"step": 0, "tokens_seen": 0, "val": val_m, "mean_gates": dict(zip(CHANNEL_NAMES, [round(x, 4) for x in mean_g]))}
            history.append(rec)
            with open(out_dir / "train_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[eval step=0] val_bpb={val_m['bpb']:.4f} ppl={val_m['tok_ppl']:.2f} qwen_eq={val_m.get('qwen_equiv_ppl', 'n/a')}", flush=True)

    mix_stats: dict = {}
    loader, start_pos = build_train_loader(
        tokenizer,
        split_meta,
        excluded_docs=val_docs + test_docs,
        start_pos=None if start_key < 0 else key_to_pos(start_key),
        rank=rank,
        world_size=world_size,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        data_dir=Path(args.data_dir),
        prefetch_shards=args.prefetch_shards,
        shard_list_cache=Path(args.data_dir) / "shard_list.txt",
        eos_id=mcfg.eos_id,
        min_int_score=args.data_min_int_score,
        aux=[(a.split(":")[0], float(a.split(":")[1])) for a in args.aux_data],
        aux_dir=Path(args.aux_dir) if args.aux_dir else None,
        mix_stats=mix_stats,
    )
    if _is_main(rank):
        print(f"[train] data start (shard_idx, row) = {start_pos}", flush=True)

    ddp_model.train()
    running_loss = 0.0
    running_cnt = 0
    t_log = time.perf_counter()
    tok_log = 0
    latest_key = pos_to_key(*start_pos)
    last_val: tuple[int, float] | None = None

    try:
        while tokens_seen < args.target_tokens:
            lr_mult = _get_lr_mult(step, tokens_seen)
            opt.set_lr_mult(lr_mult)

            opt.zero_grad(set_to_none=True)
            step_loss_sum = torch.zeros((), device=dev)
            for acc_i in range(args.grad_accum):
                batch_cpu, r_key = loader.next_batch()
                latest_key = max(latest_key, r_key)
                blk = batch_cpu.to(dev, non_blocking=True)
                x = blk[:, :-1]
                y = blk[:, 1:]

                sync_ctx = ddp_model.no_sync() if (world_size > 1 and acc_i < args.grad_accum - 1) else torch.enable_grad()
                with sync_ctx:
                    with _autocast(dev, amp_dtype):
                        loss, _ = ddp_model(x, targets=y)
                        loss_scaled = loss / args.grad_accum
                    scaler.scale(loss_scaled).backward()
                    step_loss_sum += loss.detach().float()
                if dev.type == "xla":
                    _mark_step(dev)  # one graph per micro-batch: activations are freed between accumulation steps

            if not _opt_step() and _is_main(rank):
                print(f"[warn] step {step}: non-finite grad norm, step skipped", flush=True)
            _mark_step(dev)

            step += 1
            tokens_seen += tokens_per_step
            tok_log += tokens_per_step
            running_loss += step_loss_sum / args.grad_accum  # stays on GPU until the next log line
            running_cnt += 1

            # Sync exact stopping/eval flags from rank 0 so both ranks stay in lockstep.
            do_eval = _broadcast_int(1 if (tokens_seen >= next_eval_tokens or tokens_seen >= args.target_tokens) else 0, 0, dev, world_size)
            do_stop = _broadcast_int(1 if (tokens_seen >= args.target_tokens or (time.perf_counter() - t_start) >= max_sec) else 0, 0, dev, world_size)

            if step % 50 == 0 and _is_main(rank):
                dt = max(1e-6, time.perf_counter() - t_log)
                avg_l = float(running_loss) / max(1, running_cnt)
                print(
                    f"[step {step:6d}] tok={tokens_seen/1e9:.3f}B | loss={avg_l:.4f} | "
                    f"mult={lr_mult:.3f} (adam={args.lr_adam*lr_mult:.2e}) | speed={tok_log/dt:,.0f} tok/s | elapsed={(time.perf_counter()-t_start)/3600:.2f}h"
                    + (" | mix=" + ",".join(f"{k}:{v / max(1, sum(mix_stats.values())):.2f}" for k, v in mix_stats.items()) if mix_stats else ""),
                    flush=True,
                )
                running_loss, running_cnt, tok_log, t_log = 0.0, 0, 0, time.perf_counter()

            if args.save_decay_ckpt and tokens_seen == decay_start_tokens and _is_main(rank):
                _save_checkpoint(ckpt_dir / "ckpt_decay_start.pt", raw_model, opt, scaler, step, tokens_seen, latest_key, best_val_bpb)
                print(f"[decay-ckpt] saved at tok={tokens_seen:,} step={step}", flush=True)

            if args.weight_avg != "none" and tokens_seen >= next_snap_tokens and not do_stop:
                if _is_main(rank):
                    snap_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(_weights_cpu(), str(snap_dir / f"snap_{tokens_seen:013d}.pt"))
                    print(f"[snap] tok={tokens_seen/1e9:.3f}B mult={lr_mult:.3f}", flush=True)
                while next_snap_tokens <= tokens_seen:
                    next_snap_tokens += args.snapshot_every_tokens

            if do_eval or do_stop:
                val_m, mean_g = evaluate_split_ddp(
                    raw_model, tokenizer, val_docs, dev, rank, world_size, seq_len=args.seq_len, qwen_tokens=qwen_val_toks, amp_dtype=amp_dtype
                )
                best_val_bpb = min(best_val_bpb, float(val_m["bpb"]))
                last_val = (tokens_seen, float(val_m["bpb"]))

                # Conservative minimum data position across all DDP ranks for clean resume.
                safe_key = latest_key
                if world_size > 1:
                    rt = torch.tensor([latest_key], dtype=torch.int64, device=dev)
                    dist.all_reduce(rt, op=dist.ReduceOp.MIN)
                    safe_key = int(rt.item())

                if _is_main(rank):
                    rec = {
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "elapsed_hr": round((time.perf_counter() - t_start) / 3600.0, 3),
                        "data_pos": list(key_to_pos(safe_key)),
                        "val": val_m,
                        "mean_gates": dict(zip(CHANNEL_NAMES, [round(x, 4) for x in mean_g])),
                    }
                    history.append(rec)
                    with open(out_dir / "train_log.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    _save_checkpoint(
                        ckpt_dir / "checkpoint.pt", raw_model, opt, scaler, step, tokens_seen, safe_key, best_val_bpb
                    )
                    print(
                        f"[ckpt step={step}] tok={tokens_seen/1e9:.3f}B | val_bpb={val_m['bpb']:.4f} "
                        f"qwen_eq={val_m.get('qwen_equiv_ppl', 'n/a')} | best_bpb={best_val_bpb:.4f}",
                        flush=True,
                    )
                next_eval_tokens += args.eval_every_tokens
                ddp_model.train()

            if do_stop:
                break
    finally:
        loader.close()

    # LAWA: try averages of the last k cooldown snapshots (+ final weights); keep whichever is best on val.
    avg_report: dict[str, object] = {}
    if args.weight_avg != "none":
        if world_size > 1:
            dist.barrier()
        snaps = sorted(snap_dir.glob("snap_*.pt")) if snap_dir.exists() else []
        if snaps:
            final_sd = _weights_cpu()
            final_bpb = last_val[1] if (last_val is not None and last_val[0] == tokens_seen) else None  # same on all ranks
            if final_bpb is None:
                final_bpb = float(evaluate_split_ddp(raw_model, tokenizer, val_docs, dev, rank, world_size, seq_len=args.seq_len,
                                                     qwen_tokens=qwen_val_toks, amp_dtype=amp_dtype)[0]["bpb"])
            results = {"final": final_bpb}
            best_name, best_sd = "final", None
            for k in sorted({min(k, len(snaps)) for k in (1, 3, 5, len(snaps))}):
                avg = {n: t.to(torch.float32).clone() for n, t in final_sd.items()}
                for sp in snaps[-k:]:
                    sd = torch.load(str(sp), map_location="cpu", weights_only=True)
                    for n in avg:
                        avg[n] += sd[n].to(torch.float32)
                avg = {n: (t / (k + 1)).to(final_sd[n].dtype) for n, t in avg.items()}
                raw_model.load_state_dict(avg, strict=False)
                vm, _ = evaluate_split_ddp(raw_model, tokenizer, val_docs, dev, rank, world_size, seq_len=args.seq_len,
                                           qwen_tokens=qwen_val_toks, amp_dtype=amp_dtype)
                name = f"avg_final+last{k}"
                results[name] = float(vm["bpb"])
                if _is_main(rank):
                    print(f"[lawa] {name}: val_bpb={vm['bpb']:.4f} (final {final_bpb:.4f})", flush=True)
                if results[name] < results[best_name]:
                    best_name, best_sd = name, avg
            raw_model.load_state_dict(best_sd if best_sd is not None else final_sd, strict=False)
            avg_report = {"val_bpb": results, "chosen": best_name, "snapshots": [p.name for p in snaps]}
            best_val_bpb = min(best_val_bpb, results[best_name])
    if _is_main(rank):
        w16 = {k: v.detach().to(torch.bfloat16).cpu() for k, v in raw_model.state_dict().items()
               if not k.startswith("tables.") and v.is_floating_point()}
        torch.save(w16, str(out_dir / "weights_bf16.pt"))

    # Final held-out test evaluation + Stage 3 hot-swap & Stage 4 sample generation.
    test_m, test_gates = evaluate_split_ddp(
        raw_model, tokenizer, test_docs, dev, rank, world_size, seq_len=args.seq_len, qwen_tokens=qwen_test_toks, amp_dtype=amp_dtype
    )
    if world_size > 1:
        dist.destroy_process_group()
    if _is_main(rank):
        summary = {
            "tokens_seen": tokens_seen,
            "steps": step,
            "best_val_bpb": best_val_bpb,
            "test": test_m,
            "test_mean_gates": dict(zip(CHANNEL_NAMES, [round(x, 4) for x in test_gates])),
            "weight_avg": avg_report,
            "config": {k: v for k, v in vars(args).items() if k not in ("input_roots",)},
            "qwen35_baseline": qwen_info,
        }
        if qwen_info:
            q_tbpb = float(qwen_info["test"]["bpb"])
            summary["vs_qwen35_test_bpb_diff"] = round(float(test_m["bpb"]) - q_tbpb, 4)
        (out_dir / "train_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[test] bpb={test_m['bpb']:.4f} tok_ppl={test_m['tok_ppl']:.2f} qwen_eq={test_m.get('qwen_equiv_ppl', 'n/a')}", flush=True)
        if args.extra_eval:
            extra = {}
            for spec in args.extra_eval:
                name, path = spec.split("=", 1)
                em, _ = evaluate_split_ddp(raw_model, tokenizer, load_jsonl_docs(Path(path)), dev, 0, 1, seq_len=args.seq_len, amp_dtype=amp_dtype)
                extra[name] = em
                print(f"[extra-eval] {name}: bpb={em['bpb']:.4f}", flush=True)
            summary["extra_eval"] = extra
            summary["mix_chars"] = mix_stats
            (out_dir / "train_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if args.skip_stages:
            return

        # Stage 3 mutates wsp_* buffers in-memory AFTER checkpoint was safely written.
        s3 = run_stage3_edits(raw_model, tokenizer, test_docs, edits_path, specs_path, dev)
        (out_dir / "stage3_edits.json").write_text(json.dumps(s3, indent=2), encoding="utf-8")
        print(f"[stage3] canon={s3['post_edit']['canon_hits']} para={s3['post_edit']['para_hits']} drift={s3['unrelated_argmax_drift_pct']}%", flush=True)

        run_stage4_generations(raw_model, tokenizer, dev, out_dir / "generations.txt")


if __name__ == "__main__":
    main()
