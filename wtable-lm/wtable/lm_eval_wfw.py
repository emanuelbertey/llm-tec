"""lm-evaluation-harness adapter for HybridFineWebLM (registered as model ``wfw``).

Scoring follows the HF causal-LM path of lm-eval 0.4.x (TemplateLM._encode_pair: trailing context spaces move to the
continuation, whole string encoded then split), with two model-specific rules:
  * every sequence starts with <|eos|> (id 0), exactly as every training document did;
  * sequences longer than max_len + 1 tokens are cut from the left (the continuation is always kept whole).
The fused (neural + 18 table channels) distribution is what gets scored, i.e. the model as trained and evaluated.

  python -m lm_eval --model wfw --model_args weights=weights_bf16.pt,tables=tables_fw.pt,tokenizer=bpe32k.json,config=train_metrics.json \
      --tasks hellaswag --batch_size 8            (after: import lm_eval_wfw, or use run_lmeval() below)

model_args:
  weights    weights_bf16.pt (final) or checkpoint.pt (uses ckpt["model"])
  tables     tables_fw.pt (8 GB, loaded onto the device)
  tokenizer  bpe32k.json
  config     train_metrics.json (reads its "config": model_size, seq_len and architecture flags); optional
  calib      optional gate-calibration JSON {"scale": [18], "bias": [18], "nn_temp": float} (see apply_calibration)
  rules      optional WSP rule file (PHRASE:/PAIR:/DEL_ lines) hot-swapped into the tables before scoring
  device     cuda | cpu (default cuda if available); dtype auto | fp16 | bf16 | fp32; batch_size; max_len
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lm_eval.api.model import TemplateLM  # noqa: E402
from lm_eval.api.registry import register_model  # noqa: E402

from model_fw import HybridFineWebLM, ModelConfig  # noqa: E402
from sparse_engine import NUM_CHANNELS, SparseTableBankFW  # noqa: E402

ARCH_KEYS = ("value_embeds", "unet_skips", "mlp_act", "logit_softcap", "zero_init_proj")


def build_model(weights: str | None, tables: str | SparseTableBankFW, config: str | dict | None = None,
                device: str = "cpu", max_len: int | None = None) -> HybridFineWebLM:
    """Rebuild HybridFineWebLM exactly as train_fw.py does, then load trained (non-table) weights."""
    cfg = {}
    if isinstance(config, dict):
        cfg = config.get("config", config)
    elif config:
        cfg = json.loads(Path(config).read_text(encoding="utf-8")).get("config", {})
    if cfg.get("no_tables"):  # table-free baseline (train_fw.py --no-tables)
        bank = None
        vs, eos = int(cfg.get("vocab_size", 32768)), int(cfg.get("eos_id", 0))
    else:
        bank = tables if isinstance(tables, SparseTableBankFW) else SparseTableBankFW.load_tables(tables, map_location=device)
        vs, eos = bank.cfg.vocab_size, bank.cfg.eos_id
    seq_len = int(max_len or cfg.get("seq_len", 1024))
    if cfg.get("model_size", "100m") == "100m":
        mcfg = ModelConfig.scale_100m(vocab_size=vs, max_seq_len=seq_len, eos_id=eos)
    elif cfg.get("model_size") == "pilot":
        mcfg = ModelConfig(vocab_size=vs, max_seq_len=seq_len, chunk_t=64, eos_id=eos)
    else:  # explicit ModelConfig fields (tests)
        mcfg = ModelConfig(**{k: v for k, v in cfg.items() if k in ModelConfig.__dataclass_fields__})
    for k in ARCH_KEYS:
        if k in cfg:
            setattr(mcfg, k, cfg[k])
    mcfg.no_tables = bool(cfg.get("no_tables", False))
    if int(cfg.get("d_ff", 0) or 0) > 0:
        mcfg.d_ff = int(cfg["d_ff"])
    model = HybridFineWebLM(mcfg, bank).to(device)
    if weights:
        sd = torch.load(weights, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
            sd = sd["model"]
        sd = {k: v for k, v in sd.items() if not k.startswith("tables.")}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not k.startswith("tables.")]
        float_missing = [k for k in missing if model.state_dict()[k].is_floating_point() and "rope" not in k]
        if float_missing or unexpected:
            raise RuntimeError(f"weight mismatch: missing={float_missing[:8]} unexpected={list(unexpected)[:8]}")
    return model.eval()


def apply_calibration(model: HybridFineWebLM, calib: dict | str | None) -> HybridFineWebLM:
    """Zero-GD gate calibration: gates' = gates * scale + bias (bias only where a channel has candidates), and the
    neural logits divided by nn_temp. Identity when calib is None. Reversible via model._calib_orig."""
    if calib is None:
        return model
    if isinstance(calib, str):
        calib = json.loads(Path(calib).read_text(encoding="utf-8"))
    dev = next(model.parameters()).device
    scale = torch.tensor(calib.get("scale", [1.0] * NUM_CHANNELS), dtype=torch.float32, device=dev)
    bias = torch.tensor(calib.get("bias", [0.0] * NUM_CHANNELS), dtype=torch.float32, device=dev)
    nn_temp = float(calib.get("nn_temp", 1.0))
    if not hasattr(model, "_calib_orig"):
        model._calib_orig = (model.compute_gates, model._nn_logits)
    orig_gates, orig_nn = model._calib_orig

    def compute_gates(h_flat, hit_flags):
        return orig_gates(h_flat, hit_flags) * scale + bias * (hit_flags.to(torch.float32) > 0)

    def nn_logits(h):
        return orig_nn(h) / nn_temp

    model.compute_gates = compute_gates
    model._nn_logits = nn_logits
    return model


@torch.no_grad()
def score_token_batch(model: HybridFineWebLM, seqs: list[list[int]], n_cont: list[int], amp_dtype=None,
                      chunk_t: int = 64) -> list[tuple[float, bool, list[float]]]:
    """Score the last n_cont[i] tokens of each token sequence seqs[i] (already eos-prefixed and <= max_len + 1).
    Returns (sum logprob, all-greedy, per-token logprobs) per sequence. Right padding cannot leak (causal)."""
    dev = next(model.parameters()).device
    eos = int(model.cfg.eos_id)
    T = max(len(s) for s in seqs) - 1
    B = len(seqs)
    inp = torch.full((B, T), eos, dtype=torch.long)
    tgt = torch.full((B, T), -1, dtype=torch.long)
    for i, s in enumerate(seqs):
        L = len(s) - 1
        inp[i, :L] = torch.tensor(s[:-1])
        st = L - n_cont[i]
        tgt[i, st:L] = torch.tensor(s[1 + st:])
    inp, tgt = inp.to(dev), tgt.to(dev)
    ctx = torch.autocast(dev.type, dtype=amp_dtype) if (amp_dtype is not None and dev.type == "cuda") else torch.autocast("cpu", enabled=False)
    with ctx:
        hidden, toks, scrs, hits = model.forward_backbone_with_lookup(inp)
    lp = torch.zeros((B, T), dtype=torch.float32, device=dev)
    greedy = torch.ones((B, T), dtype=torch.bool, device=dev)
    for t0 in range(0, T, chunk_t):
        t1 = min(T, t0 + chunk_t)
        y = tgt[:, t0:t1]
        if not bool((y >= 0).any()):
            continue
        with ctx:
            logits, _ = model.fuse_slice(hidden, toks, scrs, hits, t0, t1)
        logits = logits.float().view(B, t1 - t0, -1)
        logp = F.log_softmax(logits, dim=-1)
        ys = y.clamp(min=0)
        lp[:, t0:t1] = logp.gather(-1, ys.unsqueeze(-1)).squeeze(-1)
        greedy[:, t0:t1] = logits.argmax(-1) == ys
    out = []
    for i in range(B):
        m = tgt[i] >= 0
        v = lp[i][m]
        out.append((float(v.sum()), bool(greedy[i][m].all()), v.tolist()))
    return out


@torch.no_grad()
def shrink_tables(tables, frac: float, skip=("wsp_phrase", "wsp_fact")) -> dict:
    """Simulate a table with `frac` x the slots: the compiler keeps the top 0.65*M keys by count, so a smaller table
    holds the highest-count fraction of today's entries. Per hashed corpus channel keep the top `frac` of occupied
    buckets by quantized count (ties at the cut level broken by a fixed slot hash); empty the rest (cnt = 0 = miss).
    Rule channels and the small direct tables are left alone."""
    from sparse_engine import HASHED_TABLE_SPECS

    out = {}
    for name, _, _ in HASHED_TABLE_SPECS:
        if name in skip or frac >= 1.0:
            continue
        cnt = getattr(tables, f"{name}_cnt")
        hist = torch.bincount(cnt.to(torch.int64), minlength=256)
        occ = int(hist[1:].sum())
        keep_n = int(round(frac * occ))
        above, level = 0, 255
        while level > 0 and above + int(hist[level]) <= keep_n:  # whole levels kept from the top
            above += int(hist[level])
            level -= 1
        need = keep_n - above  # how many of the cut level survive
        p = need / max(1, int(hist[level])) if level > 0 else 0.0
        idx = torch.arange(cnt.numel(), device=cnt.device, dtype=torch.int64)
        u = ((idx * 2654435761) % 1000003).to(torch.float32) / 1000003.0
        drop = (cnt.to(torch.int64) < level) | ((cnt.to(torch.int64) == level) & (u >= p))
        drop &= cnt > 0
        cnt[drop] = 0
        getattr(tables, f"{name}_tok")[drop] = -1
        getattr(tables, f"{name}_val")[drop] = 0
        out[name] = {"occupied": occ, "kept": int((cnt > 0).sum()), "cut_level": level}
        del idx, u, drop
    return out


@register_model("wfw")
class WFWLM(TemplateLM):
    def __init__(self, weights: str | None = None, tables: str | None = None, tokenizer: str | None = None,
                 config: str | None = None, calib: str | None = None, rules: str | None = None,
                 prefix_map: str | None = None,
                 device: str | None = None, dtype: str = "auto", batch_size: int | str = 8,
                 max_len: int | None = None, model: HybridFineWebLM | None = None, tok=None, **kw) -> None:
        super().__init__()
        from tokenizers import Tokenizer

        self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = tok if tok is not None else Tokenizer.from_file(str(tokenizer))
        self.model = model if model is not None else build_model(weights, tables, config, str(self._device), max_len)
        if calib:
            apply_calibration(self.model, calib)
        if rules:
            self.add_rules(Path(rules).read_text(encoding="utf-8").splitlines())
        # retrieval: {lm-eval context string: text prepended to it} (retr_fw.py prefix map; empty = no retrieval)
        self.prefix_map = json.loads(Path(prefix_map).read_text(encoding="utf-8")) if prefix_map else {}
        self.prefix_hits = 0
        self.max_len = int(max_len or self.model.cfg.max_seq_len)
        self.batch_size = 8 if str(batch_size).startswith("auto") else int(batch_size)
        if dtype == "auto":
            bf16 = self._device.type == "cuda" and torch.cuda.get_device_capability(self._device)[0] >= 8
            self.amp = (torch.bfloat16 if bf16 else torch.float16) if self._device.type == "cuda" else None
        else:
            self.amp = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}[dtype]

    # --- tokenizer plumbing -------------------------------------------------------------------------------------
    @property
    def eot_token_id(self) -> int:
        return int(self.model.cfg.eos_id)

    def tok_encode(self, string: str, add_special_tokens: bool | None = None, **kw) -> list[int]:
        return self.tok.encode(string).ids

    def tok_decode(self, ids, **kw) -> str:
        return self.tok.decode(list(ids))

    def add_rules(self, lines: list[str], replace: bool = True) -> dict:
        """Hot-swap WSP rules (PHRASE:/PAIR:/DEL_PHRASE:/DEL_PAIR: lines) into the tables.
        replace=False appends targets to an existing key's row (up to k) instead of resetting it to one target."""
        from kb_fw import compile_kb_rules

        tb = self.model.tables
        rules = compile_kb_rules([l for l in lines if l.strip() and not l.startswith("#")],
                                 encode_fn=self.tok_encode, concept_id_of_tok=tb.concept_of_tok.cpu().numpy(),
                                 tok_rarity=tb.tok_rarity.cpu().numpy(), base_count=5e7)
        res = tb.hot_swap_wsp(rules, replace_existing=replace)
        res["compiled"] = len(rules)
        return res

    def loglikelihood(self, requests, disable_tqdm: bool = False):
        if self.prefix_map:
            from types import SimpleNamespace
            reqs = []
            for r in requests:
                c, x = r.args
                p = self.prefix_map.get(c)
                self.prefix_hits += p is not None
                reqs.append(SimpleNamespace(args=((p + c) if p else c, x)))
            requests = reqs
        return super().loglikelihood(requests, disable_tqdm=disable_tqdm)

    # --- scoring --------------------------------------------------------------------------------------------------
    def _prep(self, ctx: list[int], cont: list[int]) -> tuple[list[int], int]:
        seq = ([] if ctx[:1] == [self.eot_token_id] else [self.eot_token_id]) + list(ctx) + list(cont)
        seq = seq[-(self.max_len + 1):]
        return seq, min(len(cont), len(seq) - 1)

    def _loglikelihood_tokens(self, requests, disable_tqdm: bool = False, **kw):
        from tqdm import tqdm

        prepped = [self._prep(c, x) for _, c, x in requests]
        order = sorted(range(len(prepped)), key=lambda i: -len(prepped[i][0]))
        res: list = [None] * len(prepped)
        bs = self.batch_size
        for b in tqdm(range(0, len(order), bs), disable=disable_tqdm, desc="wfw loglikelihood"):
            idx = order[b:b + bs]
            out = score_token_batch(self.model, [prepped[i][0] for i in idx], [prepped[i][1] for i in idx], self.amp,
                                    self.model.cfg.chunk_t)
            for i, (s, g, _) in zip(idx, out):
                res[i] = (s, g)
                if requests[i][0] is not None:
                    self.cache_hook.add_partial("loglikelihood", requests[i][0], (s, g))
        return res

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False) -> list[float]:
        """Whole-document log-likelihood with non-overlapping max_len windows, each restarting from <|eos|>
        (same convention as our BPB eval: context resets at window starts)."""
        out = []
        for (text,) in [r.args for r in requests]:
            ids = self.tok_encode(text)
            total = 0.0
            for s in range(0, len(ids), self.max_len):
                win = ids[s:s + self.max_len]
                total += score_token_batch(self.model, [[self.eot_token_id] + win], [len(win)], self.amp)[0][0]
            out.append(total)
        return out

    @torch.no_grad()
    def generate_until(self, requests, disable_tqdm: bool = False) -> list[str]:
        """Greedy decoding (full recompute per step; fine for short answers)."""
        outs = []
        for ctx, gen_kwargs in [r.args for r in requests]:
            until = gen_kwargs.get("until", []) or []
            until = [until] if isinstance(until, str) else list(until)
            max_new = int(gen_kwargs.get("max_gen_toks", 64))
            ids = [self.eot_token_id] + self.tok_encode(ctx)
            gen: list[int] = []
            text = ""
            for _ in range(max_new):
                cur = (ids + gen)[-self.max_len:]
                x = torch.tensor([cur], device=self._device)
                ac = torch.autocast(self._device.type, dtype=self.amp) if self.amp is not None else torch.autocast("cpu", enabled=False)
                with ac:
                    hidden, toks, scrs, hits = self.model.forward_backbone_with_lookup(x)
                    logits, _ = self.model.fuse_slice(hidden, toks, scrs, hits, len(cur) - 1, len(cur))
                nxt = int(logits.float().argmax(-1))
                if nxt == self.eot_token_id:
                    break
                gen.append(nxt)
                text = self.tok_decode(gen)
                if any(u in text for u in until):
                    break
            for u in until:
                if u in text:
                    text = text.split(u)[0]
            outs.append(text)
        return outs


def run_lmeval(lm: WFWLM, tasks: list[str], limit: int | None = None, out_path: str | None = None, **kw) -> dict:
    """simple_evaluate wrapper returning {task: {metric: value}} (and the raw results JSON if out_path)."""
    from lm_eval import simple_evaluate
    from lm_eval.tasks import TaskManager

    tm = kw.pop("task_manager", None) or TaskManager(include_path=str(Path(__file__).resolve().parent / "lm_tasks"))
    r = simple_evaluate(model=lm, tasks=tasks, limit=limit, num_fewshot=0, task_manager=tm, **kw)
    summ = {t: {k: v for k, v in m.items() if isinstance(v, float)} for t, m in r["results"].items()}
    if out_path:
        Path(out_path).write_text(json.dumps({"summary": summ, "results": r["results"], "configs": r.get("configs")},
                                             indent=1, default=str), encoding="utf-8")
    return summ


if __name__ == "__main__":  # python lm_eval_wfw.py weights=... tables=... tokenizer=... config=... tasks=a,b out=x.json
    kv = dict(a.split("=", 1) for a in sys.argv[1:])
    tasks = kv.pop("tasks").split(",")
    out = kv.pop("out", None)
    lim = kv.pop("limit", None)
    lm = WFWLM(**kv)
    print(json.dumps(run_lmeval(lm, tasks, limit=int(lim) if lim else None, out_path=out), indent=1))
