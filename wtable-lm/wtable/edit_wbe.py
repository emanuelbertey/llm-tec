"""WikiBigEdit sequential knowledge editing: table model (T) vs no-table baseline (B).

One process = one GPU = one model. It runs a list of steps in order (--plan JSON):
  {"mode": "base"}                                   pre-edit scores on dev + the 10k stream (update/rephrase/loc)
  {"mode": "dev", "method": M, "grid": [hp, ...]}    each hp: fresh model, edit the 500 dev facts (5 batches of 100),
                                                     score on them; best hp by dev score (below) -> out/dev_M.json
  {"mode": "run", "method": M, "hp": "best"|{...}}   stream edits 10 -> 100 -> 1k -> 10k (batches of 10 up to 100,
                                                     then 100), full eval at each N point -> out/run_M.json

Methods: wsp_v2 (training-free edit layer of edit_overlay.py, T or B: no weight or table change), wsp (T only, no
gradient: rule lines written into the WSP table channels), ft (full fine-tune of the NN on the edited QA
pairs, optional L-inf box around the original weights = FT-L; on T the tables stay fixed), lora (one rank-r adapter
trained on across batches), lora_merge (fresh adapter per batch, merged into the weights with factor alpha).

Scoring (generation, Mirage-style): prompt "Question: {q}\\nAnswer:", greedy <= 16 tokens, cut at the first newline,
SQuAD-normalized EM and token F1; answers are not truncated to the reference length. loc keep = the locality question's
generation is unchanged from the pre-edit model. Side effects: val BPB (FineWeb-Edu held-out val docs), argmax drift
on 400 val prefixes, dev-9 at N = 1k and 10k.
Dev score (fixed before any run) = mean(update, rephrase, persona F1) x (0.5 + 0.5 x loc keep / 100).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import string
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

POINTS = [10, 100, 1000, 10000]
MAX_NEW = 16


# --------------------------------------------------------------------------------------------- scoring helpers
def norm(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em_f1(pred: str, gold: str) -> tuple[float, float]:
    p, g = norm(pred), norm(gold)
    em = float(p == g)
    pt, gt = p.split(), g.split()
    common = Counter(pt) & Counter(gt)
    ns = sum(common.values())
    if not pt or not gt or ns == 0:
        return em, float(pt == gt)
    pr, rc = ns / len(pt), ns / len(gt)
    return em, 2 * pr * rc / (pr + rc)


def prompt(q: str) -> str:
    return f"Question: {q}\nAnswer:"


class Ctx:
    def __init__(self, a):
        from tokenizers import Tokenizer
        from lm_eval_wfw import WFWLM, build_model

        self.a = a
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = Tokenizer.from_file(a.tok)
        self.is_T = a.model == "T"
        t = time.time()
        self.model = build_model(a.weights, str(Path(a.art) / "tables_fw.pt") if self.is_T else None, a.config,
                                 str(self.dev))
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.lm = WFWLM(model=self.model, tok=self.tok, device=str(self.dev), batch_size=32)
        self.amp = self.lm.amp
        self.eos = int(self.model.cfg.eos_id)
        self.nn_orig = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items() if not k.startswith("tables.")}
        self.wsp_orig = {}
        if self.is_T:
            tb = self.model.tables
            for n in ("wsp_phrase", "wsp_fact"):
                for f in ("tag", "cnt", "tok", "val"):
                    self.wsp_orig[f"{n}_{f}"] = getattr(tb, f"{n}_{f}").detach().cpu().clone()
        self.load_s = round(time.time() - t, 1)
        data = json.load(open(a.data, encoding="utf-8"))
        self.devset, self.stream = data["dev"], data["stream"]
        self.pool = data.get("pool", [])  # unused T1 facts: dev-time distractor edits only, never scored
        self._edges = None
        from eval_common import load_jsonl_docs
        self.val_docs = load_jsonl_docs(Path(a.val_docs))
        ids = [self.tok.encode(d).ids[:32] for d in self.val_docs[:400]]
        self.drift_seqs = [[self.eos] + x for x in ids if len(x) >= 8]

    # ---- state reset between dev configs
    def reset(self):
        with torch.no_grad():
            sd = self.model.state_dict()
            for k, v in self.nn_orig.items():
                sd[k].copy_(v.to(sd[k].device))
            if self.is_T:
                tb = self.model.tables
                for k, v in self.wsp_orig.items():
                    getattr(tb, k).copy_(v.to(getattr(tb, k).device))
        self.model.edit_overlay = None
        remove_lora(self.model)

    def word_edges(self):
        """Per token id: does its text start / end with a letter or digit (byte fragments count as word-internal)."""
        if self._edges is None:
            st, en = [], []
            for i in range(self.tok.get_vocab_size()):
                t = self.tok.decode([i])
                # byte-fragment chars (U+FFFD) count as word-internal; <|eos|> (empty) is a boundary
                st.append(bool(t) and (t[0].isalnum() or t[0] == "�"))
                en.append(bool(t) and (t[-1].isalnum() or t[-1] == "�"))
            self._edges = (st, en)
        return self._edges

    @torch.no_grad()
    def last_hidden(self, qs: list[str], bs: int = 64) -> torch.Tensor:
        """Final hidden state at the last prompt position of 'Question: {q}\nAnswer:' (overlay off) -> [n, D]."""
        ovl, self.model.edit_overlay = self.model.edit_overlay, None
        enc = [[self.eos] + self.tok.encode(prompt(q)).ids for q in qs]
        out = torch.zeros((len(qs), self.model.cfg.d_model), device=self.dev)
        by_len: dict[int, list[int]] = {}
        for i, e in enumerate(enc):
            by_len.setdefault(len(e), []).append(i)
        for L, idx in by_len.items():
            for b in range(0, len(idx), bs):
                ii = idx[b:b + bs]
                x = torch.tensor([enc[i] for i in ii], device=self.dev)
                with self.autocast():
                    h = self.model.forward_backbone_with_lookup(x)[0]
                out[torch.tensor(ii, device=self.dev)] = h[:, -1].float()
        self.model.edit_overlay = ovl
        return out

    def autocast(self):
        if self.amp is None:
            return torch.autocast("cpu", enabled=False)
        return torch.autocast(self.dev.type, dtype=self.amp)

    # ---- greedy generation, batched by prompt length
    @torch.no_grad()
    def generate(self, qs: list[str], bs: int = 64) -> list[str]:
        enc = [[self.eos] + self.tok.encode(prompt(q)).ids for q in qs]
        out: list[str] = [""] * len(qs)
        by_len: dict[int, list[int]] = {}
        for i, e in enumerate(enc):
            by_len.setdefault(len(e), []).append(i)
        for L, idx in by_len.items():
            for b in range(0, len(idx), bs):
                ii = idx[b:b + bs]
                x = torch.tensor([enc[i] for i in ii], device=self.dev)
                with self.autocast():
                    g = self.model.generate(x, max_new_tokens=MAX_NEW, temperature=0.0, stop_on_eos=False)
                for j, i in enumerate(ii):
                    toks = g[j, L:].tolist()
                    if self.eos in toks:
                        toks = toks[:toks.index(self.eos)]
                    out[i] = self.tok.decode(toks).split("\n")[0].strip()
        return out

    def score(self, qs, golds):
        preds = self.generate(qs)
        ems, f1s = zip(*[em_f1(p, g) for p, g in zip(preds, golds)]) if qs else ((), ())
        return {"em": 100 * sum(ems) / max(1, len(ems)), "f1": 100 * sum(f1s) / max(1, len(f1s)), "n": len(qs)}, preds

    @torch.no_grad()
    def argmax_now(self) -> list[int]:
        res = []
        by_len: dict[int, list[int]] = {}
        for i, s in enumerate(self.drift_seqs):
            by_len.setdefault(len(s), []).append(i)
        res = [0] * len(self.drift_seqs)
        for L, idx in by_len.items():
            x = torch.tensor([self.drift_seqs[i] for i in idx], device=self.dev)
            with self.autocast():
                lg, _, _ = self.model.prefill(x)
            for j, i in enumerate(idx):
                res[i] = int(lg[j].argmax())
        return res

    @torch.no_grad()
    def val_bpb(self, n_docs: int) -> float:
        from train_fw import evaluate_split_ddp
        m, _ = evaluate_split_ddp(self.model, self.tok, self.val_docs[:n_docs], self.dev, 0, 1, seq_len=1024,
                                  batch_size=8, amp_dtype=self.amp or torch.float16)
        return float(m["bpb"])

    def dev9(self) -> dict:
        from lm_eval_wfw import run_lmeval
        tasks = ["qasc", "scienceqa_nat", "csqa_cloze", "social_iqa", "xstorycloze_en", "cbt_cn", "cbt_ne", "codah", "art"]
        r = run_lmeval(self.lm, tasks)
        accs = {t: 100 * float(r[t].get("acc,none", r[t].get("acc", 0))) for t in tasks if t in r}
        return {"mean": sum(accs.values()) / max(1, len(accs)), **accs}


# --------------------------------------------------------------------------------------------- editing methods
class LoRA(nn.Module):
    def __init__(self, lin: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.A = nn.Parameter(torch.randn(r, lin.in_features, device=lin.weight.device) / math.sqrt(lin.in_features))
        self.B = nn.Parameter(torch.zeros(lin.out_features, r, device=lin.weight.device))
        self.s = alpha / r


def add_lora(model, r: int, alpha: float) -> list[LoRA]:
    mods = []
    for name, lin in model.blocks.named_modules():
        if isinstance(lin, nn.Linear):
            lo = LoRA(lin, r, alpha)
            lin._lora = lo
            lin._lora_h = lin.register_forward_hook(
                lambda m, inp, out: out + (inp[0].to(m._lora.A.dtype) @ m._lora.A.t() @ m._lora.B.t()).to(out.dtype) * m._lora.s)
            mods.append(lo)
    return mods


def merge_lora(model, factor: float):
    with torch.no_grad():
        for lin in model.blocks.modules():
            if isinstance(lin, nn.Linear) and hasattr(lin, "_lora"):
                lo = lin._lora
                lin.weight.add_((lo.B @ lo.A).to(lin.weight.dtype) * lo.s * factor)
    remove_lora(model)


def remove_lora(model):
    for lin in model.blocks.modules():
        if isinstance(lin, nn.Linear) and hasattr(lin, "_lora"):
            lin._lora_h.remove()
            del lin._lora, lin._lora_h


def qa_batch(ctx: Ctx, facts: list[dict]):
    """Token batch for '<eos>Question: {update}\\nAnswer: {ans}\\n' with loss on ' {ans}\\n' only."""
    seqs, tgts = [], []
    for f in facts:
        p = [ctx.eos] + ctx.tok.encode(prompt(f["update"])).ids
        full = [ctx.eos] + ctx.tok.encode(prompt(f["update"]) + " " + f["ans"] + "\n").ids
        if full[:len(p)] != p:  # BPE merged across the boundary: fall back to separate encodings
            full = p + ctx.tok.encode(" " + f["ans"] + "\n").ids
        seqs.append(full)
        tgts.append([-1] * (len(p) - 1) + full[len(p):] + [-1])
    L = max(len(s) for s in seqs)
    x = torch.full((len(seqs), L), ctx.eos, dtype=torch.long)
    y = torch.full((len(seqs), L), -1, dtype=torch.long)
    for i, (s, t) in enumerate(zip(seqs, tgts)):
        x[i, :len(s)] = torch.tensor(s)
        y[i, :len(t)] = torch.tensor(t[:len(s)])
    return x.to(ctx.dev), y.to(ctx.dev)


class Editor:
    """Applies batches of facts to ctx.model with one method + hyper-parameters."""

    def __init__(self, ctx: Ctx, method: str, hp: dict):
        self.ctx, self.method, self.hp = ctx, method, hp
        self.lora = None
        self.n_rules = 0
        self.rule_stats = Counter()
        if method == "ft":
            self.params = [p for n, p in ctx.model.named_parameters() if n.startswith("blocks.")
                           and (hp.get("scope", "mlp") == "all" or ".mlp." in n or "w_up" in n or "w_down" in n)]
            self.orig = [p.detach().clone() for p in self.params]
        if method == "wsp_v2":
            from edit_overlay import EditOverlay
            mu = None
            if hp.get("center", False):
                if getattr(ctx, "qa_mu", None) is None:  # fixed: mean over the dev update prompts
                    ctx.qa_mu = ctx.last_hidden([f["update"] for f in ctx.devset]).mean(0)
                mu = ctx.qa_mu
            st, en = ctx.word_edges()
            self.ovl = EditOverlay(ctx.model.cfg.d_model, ctx.dev, ctx.eos, tau=hp["tau"], margin=hp.get("margin", 3.0),
                                   window=hp.get("window", 64), mu=mu, starts_alnum=st, ends_alnum=en)
            self.nl = ctx.tok.encode("\n").ids
            ctx.model.edit_overlay = self.ovl
        if method == "lora":
            self.lora = add_lora(ctx.model, hp["r"], hp.get("alpha", 2 * hp["r"]))
            self.opt = torch.optim.AdamW([q for m in self.lora for q in m.parameters()], lr=hp["lr"], weight_decay=0.0)

    def rule_lines(self, f: dict) -> list[str]:
        v = self.hp["rules"]
        out = []
        if "a" in v:
            out.append(f"PHRASE: {prompt(f['update'])} -> {f['ans']}")
        if "b" in v:
            out.append(f"PAIR: {f['subject']} | {f['relation']} -> {f['ans']}")
        if "c" in v:
            out.append(f"PAIR: {f['subject']} | Answer -> {f['ans']}")
        return out

    mb = None  # micro-batch size in facts; halved on CUDA OOM and kept for later calls

    def _fwd_bwd(self, x, y, scaler):
        """Full-batch loss/grad via gradient accumulation over micro-batches (token-weighted mean)."""
        ctx, n = self.ctx, x.shape[0]
        while True:
            mb = min(self.mb or n, n)
            try:
                ntok = (y >= 0).sum().clamp_min(1)
                tot = 0.0
                for i in range(0, n, mb):
                    xs, ys = x[i:i + mb], y[i:i + mb]
                    w = (ys >= 0).sum() / ntok
                    with torch.enable_grad(), ctx.autocast():
                        l, _ = ctx.model(xs, targets=ys)
                    scaler.scale(l * w).backward()
                    tot += float(l.detach()) * float(w)
                return tot
            except torch.OutOfMemoryError:
                if mb <= 1:
                    raise
                self.mb = max(1, mb // 2)
                for p in self._cur_params:
                    p.grad = None
                torch.cuda.empty_cache()
                print(f"[edit] OOM at micro-batch {mb} -> {self.mb}", flush=True)

    def _train(self, params, facts, steps, lr, box=None, opt=None):
        ctx = self.ctx
        x, y = qa_batch(ctx, facts)
        self._cur_params = params
        for p in params:
            p.requires_grad_(True)
        opt = opt or torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        scaler = torch.amp.GradScaler(enabled=ctx.amp == torch.float16)
        loss = None
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = self._fwd_bwd(x, y, scaler)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            if box is not None:
                with torch.no_grad():
                    for p, o in zip(params, self.orig):
                        p.copy_(torch.max(torch.min(p, o + box), o - box))
        for p in params:
            p.requires_grad_(False)
            p.grad = None
        return loss if loss is not None else float("nan")

    def apply(self, facts: list[dict]) -> float:
        ctx, hp = self.ctx, self.hp
        if self.method == "wsp":
            lines = [l for f in facts for l in self.rule_lines(f)]
            r = ctx.lm.add_rules(lines, replace=bool(hp.get("replace", False)))
            self.n_rules += r["compiled"]
            self.rule_stats.update({"applied": r["applied"], "compiled": r["compiled"]})
            return 0.0
        if self.method == "wsp_v2":
            h = ctx.last_hidden([f["update"] for f in facts])
            for f, hv in zip(facts, h):
                spans = {tuple(ctx.tok.encode(v).ids) for v in (f["subject"], " " + f["subject"])}
                ans = ctx.tok.encode(" " + f["ans"]).ids + self.nl
                self.ovl.add((f["subject"], f["relation"]), [sp for sp in spans if sp], ans, hv)
            self.n_rules = len(self.ovl)
            return 0.0
        if self.method == "ft":
            box = hp.get("box")
            return self._train(self.params, facts, hp["steps"], hp["lr"], box=None if box in (None, 0) else float(box))
        if self.method == "lora":
            ps = [q for m in self.lora for q in m.parameters()]
            return self._train(ps, facts, hp["steps"], hp["lr"], opt=self.opt)
        if self.method == "lora_merge":
            mods = add_lora(ctx.model, hp["r"], hp.get("alpha", 2 * hp["r"]))
            ps = [q for m in mods for q in m.parameters()]
            loss = self._train(ps, facts, hp["steps"], hp["lr"])
            merge_lora(ctx.model, hp.get("merge", 0.25))
            return loss
        raise ValueError(self.method)


# --------------------------------------------------------------------------------------------- steps
def eval_facts(ctx: Ctx, facts: list[dict], loc_pre: dict[int, str]) -> dict:
    up, _ = ctx.score([f["update"] for f in facts], [f["ans"] for f in facts])
    rp, _ = ctx.score([f["rephrase"] for f in facts], [f["ans"] for f in facts])
    ps, _ = ctx.score([f["personas"] for f in facts], [f["ans"] for f in facts])
    locp = ctx.generate([f["loc"] for f in facts])
    keep = 100 * sum(norm(p) == norm(loc_pre[f["id"]]) for p, f in zip(locp, facts)) / max(1, len(facts))
    loc_f1 = 100 * sum(em_f1(p, f["loc_ans"])[1] for p, f in zip(locp, facts)) / max(1, len(facts))
    return {"update": up, "rephrase": rp, "persona": ps, "loc_keep": keep, "loc_f1": loc_f1}


def dev_score(r: dict) -> float:
    """Edit quality scaled by locality: a no-op scores ~0, losing every loc answer halves the score."""
    edit = (r["update"]["f1"] + r["rephrase"]["f1"] + r["persona"]["f1"]) / 3
    return edit * (0.5 + 0.5 * r["loc_keep"] / 100)


def step_base(ctx: Ctx, out: Path):
    t = time.time()
    res = {"model": ctx.a.model, "load_s": ctx.load_s}
    allf = ctx.devset + ctx.stream
    for ax in ("update", "rephrase", "loc"):
        golds = [f["ans"] if ax != "loc" else f["loc_ans"] for f in allf]
        s, preds = ctx.score([f[ax] for f in allf], golds)
        res[ax] = s
        if ax == "loc":
            json.dump({str(f["id"]): p for f, p in zip(allf, preds)}, open(out / "loc_pre.json", "w", encoding="utf-8"))
        if ax == "update":
            res["update_correct_ids"] = [f["id"] for f, p in zip(allf, preds) if em_f1(p, f["ans"])[0] == 1.0]
    res["val_bpb_2000"] = ctx.val_bpb(2000)
    res["sec"] = round(time.time() - t, 1)
    (out / "base.json").write_text(json.dumps(res, indent=1))
    print(f"[base] update EM {res['update']['em']:.2f} rephrase {res['rephrase']['em']:.2f} loc {res['loc']['em']:.2f} "
          f"val {res['val_bpb_2000']:.4f} ({res['sec']}s)", flush=True)


def loc_pre_map(ctx: Ctx, out: Path, facts: list[dict]) -> dict[int, str]:
    p = out / "loc_pre.json"
    if p.exists():
        m = json.load(open(p, encoding="utf-8"))
        if all(str(f["id"]) in m for f in facts):
            return {int(k): v for k, v in m.items()}
    preds = ctx.generate([f["loc"] for f in facts])
    return {f["id"]: q for f, q in zip(facts, preds)}


def step_dev(ctx: Ctx, out: Path, method: str, grid: list[dict], distract: int = 0):
    """distract > 0: the dev facts are edited shuffled among that many unused T1 facts (scale stress: same-subject
    collisions ~ the 10k stream), batches of 100; only the dev facts are scored."""
    loc_pre = loc_pre_map(ctx, out, ctx.devset)
    bpb0 = ctx.val_bpb(300)
    rows = []
    seq = list(ctx.devset)
    if distract:
        assert len(ctx.pool) >= distract, f"need {distract} pool facts, got {len(ctx.pool)} (old prep file?)"
        seq += ctx.pool[:distract]
        random.Random(0).shuffle(seq)
    for hp in grid:
        ctx.reset()
        t = time.time()
        ed = Editor(ctx, method, hp)
        losses = [ed.apply(seq[b:b + 100]) for b in range(0, len(seq), 100)]
        t_edit = time.time() - t
        r = eval_facts(ctx, ctx.devset, loc_pre)
        f0 = dict(ed.ovl.stats) if hasattr(ed, "ovl") else None
        r.update(hp=hp, dev_score=dev_score(r), val_bpb_300=ctx.val_bpb(300), val_bpb_300_pre=bpb0,
                 edit_s=round(t_edit, 1), last_loss=losses[-1], n_rules=ed.n_rules)
        if f0 is not None:
            r["ovl_stats"] = dict(ed.ovl.stats)
            r["ovl_valbpb"] = {k: ed.ovl.stats[k] - f0[k] for k in f0}
        rows.append(r)
        print(f"[dev {method}] {hp} score {r['dev_score']:.2f} up {r['update']['em']:.1f} rp {r['rephrase']['em']:.1f} "
              f"ps {r['persona']['em']:.1f} loc {r['loc_keep']:.1f} bpb {r['val_bpb_300']:.4f} ({bpb0:.4f}) "
              f"edit {t_edit:.0f}s", flush=True)
        (out / f"dev_{method}.json").write_text(json.dumps({"rows": rows}, indent=1))
    best = pick_best(rows)
    (out / f"dev_{method}.json").write_text(json.dumps({"best_hp": best["hp"], "distract": distract, "rows": rows},
                                                       indent=1))
    ctx.reset()


def pick_best(rows: list[dict]) -> dict:
    """Best dev score among rows within the plan's side-effect bound (val BPB +0.002, fixed before the runs); if none
    qualifies, the best dev score overall (this happened for every weight-editing configuration)."""
    ok = [r for r in rows if r.get("val_bpb_300", 0) - r.get("val_bpb_300_pre", 0) <= 0.002]
    return max(ok or rows, key=lambda r: r["dev_score"])


def step_run(ctx: Ctx, out: Path, method: str, hp, deadline: float, dev9: bool = True):
    if hp == "best":
        hp = json.load(open(out / f"dev_{method}.json"))["best_hp"]
    elif isinstance(hp, list):  # list of dirs whose dev_{method}.json grids were split across GPUs
        rows = [r for d in hp for r in json.load(open(out.parent / d / f"dev_{method}.json"))["rows"]]
        best = pick_best(rows)
        (out / f"dev_{method}.json").write_text(json.dumps({"best_hp": best["hp"], "rows": rows}, indent=1))
        hp = best["hp"]
        print(f"[run] best of {len(rows)} split-grid rows: {hp}", flush=True)
    ctx.reset()
    rng = random.Random(1)
    stream = ctx.stream
    loc_pre = loc_pre_map(ctx, out, stream)
    drift0 = ctx.argmax_now()
    res = {"method": method, "hp": hp, "points": [], "pre": {"val_bpb_2000": ctx.val_bpb(2000)}}  # pre dev-9: final eval
    ed = Editor(ctx, method, hp)
    n, t_edit = 0, 0.0
    for N in POINTS:
        while n < N:
            bs = 10 if n < 100 else 100
            t = time.time()
            ed.apply(stream[n:n + bs])
            t_edit += time.time() - t
            n += bs
        t = time.time()
        done = stream[:n]
        sub = done if n <= 1000 else rng.sample(done, 1000)
        first = done[:max(1, n // 10)]
        first = first if len(first) <= 500 else first[:500]
        loc_set = stream[:1000] if n >= 1000 else stream[:max(100, n)]
        r = eval_facts(ctx, sub, loc_pre)
        r["retention_first10pct"] = ctx.score([f["update"] for f in first], [f["ans"] for f in first])[0]
        locp = ctx.generate([f["loc"] for f in loc_set])
        r["loc_keep_fixed"] = 100 * sum(norm(p) == norm(loc_pre[f["id"]]) for p, f in zip(locp, loc_set)) / len(loc_set)
        f0 = dict(ed.ovl.stats) if hasattr(ed, "ovl") else None
        r["val_bpb_2000"] = ctx.val_bpb(2000)
        if f0 is not None:
            r["ovl_valbpb"] = {k: ed.ovl.stats[k] - f0[k] for k in f0}
        d1 = ctx.argmax_now()
        r["argmax_drift_pct"] = 100 * sum(a != b for a, b in zip(drift0, d1)) / len(d1)
        if N in (1000, 10000) and dev9 and time.time() < deadline - 3600:
            r["dev9"] = ctx.dev9()
        r.update(N=n, edit_s_total=round(t_edit, 1), edit_ms_per_fact=round(1000 * t_edit / n, 2),
                 eval_s=round(time.time() - t, 1), n_rules=ed.n_rules)
        if hasattr(ed, "ovl"):
            r["ovl_stats"] = dict(ed.ovl.stats)
        res["points"].append(r)
        (out / f"run_{method}.json").write_text(json.dumps(res, indent=1))
        print(f"[run {method}] N={n} up {r['update']['em']:.1f} rp {r['rephrase']['em']:.1f} ps {r['persona']['em']:.1f} "
              f"loc {r['loc_keep']:.1f}/{r['loc_keep_fixed']:.1f} ret {r['retention_first10pct']['em']:.1f} "
              f"bpb {r['val_bpb_2000']:.4f} drift {r['argmax_drift_pct']:.1f}% "
              f"dev9 {r.get('dev9', {}).get('mean', float('nan')):.2f} edit {t_edit:.0f}s", flush=True)
        if time.time() > deadline:
            print("[run] deadline reached", flush=True)
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["T", "B"], required=True)
    ap.add_argument("--art", default="")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--val_docs", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", required=True, help="JSON list of steps")
    ap.add_argument("--limit", type=int, default=0, help="smoke: shrink dev/stream/val docs")
    ap.add_argument("--deadline", type=float, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    deadline = a.deadline or time.time() + 11 * 3600
    ctx = Ctx(a)
    if a.limit:
        global POINTS
        ctx.devset = ctx.devset[:a.limit]
        ctx.stream = ctx.stream[:a.limit * 2]
        ctx.val_docs = ctx.val_docs[:20]
        POINTS = [p for p in POINTS if p <= a.limit * 2] or [a.limit]
    print(f"[{a.model}] loaded in {ctx.load_s}s on {ctx.dev} amp={ctx.amp} dev={len(ctx.devset)} stream={len(ctx.stream)}",
          flush=True)
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8")) if a.plan.endswith(".json") else json.loads(a.plan)
    for st in plan:
        t = time.time()
        if time.time() > deadline:
            print(f"[plan] deadline: skipping {st}", flush=True)
            continue
        if st["mode"] == "base":
            step_base(ctx, out)
        elif st["mode"] == "dev":
            step_dev(ctx, out, st["method"], st["grid"], distract=int(st.get("distract", 0)))
        elif st["mode"] == "run":
            step_run(ctx, out, st["method"], st.get("hp", "best"), deadline, dev9=bool(st.get("dev9", True)))
        print(f"[plan] {st['mode']} {st.get('method', '')} done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
