"""Cost on unrelated text, at scale: about 50,000 tokens of English prose and code, every build, plus how often a
freely written continuation stays identical to the unmodified model's.

Agreement on the most likely token is measured at every position. KL needs the whole distribution, so it is measured
exactly at 16 positions per chunk (3,200 in all), the same positions for every build."""
import time

import torch
import torch.nn.functional as F

import patch as P
import registry
from graft2 import apply_graft2
from host import layers, load
from nightlib import SMOKE, State, corpus, late_tensors, save
from tape2 import install_late

N = 4 if SMOKE else 100
PER = 16
tok, model = load()
dev = model.device
progs = registry.programs()
ex = torch.load("data/explore.pt")
order_last = torch.load("data/explore4.pt")["order_last"]
H1, H2 = ex["head_kl"][0][1], ex["head_kl"][1][1]
data = corpus(tok, N)
chunks = torch.cat([data["prose"], data["code"]])
domain = ["prose"] * N + ["code"] * N
g = torch.Generator().manual_seed(0)
pos = torch.stack([torch.randperm(chunks.shape[1], generator=g)[:PER] for _ in range(len(chunks))])
prompts = torch.cat([data["prose"][: N // 2, :24], data["code"][: N // 2, :24]])
host = State(late_tensors(model))
la = layers(model)[0].linear_attn


@torch.no_grad()
def passes():
    """(log-probs at the sampled positions, most likely token everywhere, continuations)"""
    lps, tops, conts = [], [], []
    for i in range(0, len(chunks), 4):
        lg = model(input_ids=chunks[i : i + 4].to(dev)).logits.float()
        tops.append(lg.argmax(-1).cpu())
        lps.append(F.log_softmax(lg.gather(1, pos[i : i + 4].to(dev)[..., None].expand(-1, -1, lg.shape[-1])), -1).cpu())
    for i in range(0, len(prompts), 10):
        out = model.generate(input_ids=prompts[i : i + 10].to(dev), max_new_tokens=36, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id or 0)
        conts += out[:, 24:].tolist()
    return torch.cat(lps), torch.cat(tops), conts


t0 = time.time()
base_lp, base_top, base_cont = passes()
print(f"unmodified model done ({time.time() - t0:.0f}s); {chunks.numel()} tokens, KL at {base_lp.shape[0] * PER} positions", flush=True)


def delete(h):
    def f():
        with torch.no_grad():
            la.out_proj.weight[:, 2 * h * 128 : 2 * h * 128 + 256] = 0
    return f


CONDS = [
    ("head deleted (first head)", delete(H1)),
    ("head deleted (both heads)", lambda: (delete(H1)(), delete(H2)())),
    ("hanoi patch", lambda: P.apply(model, P.load("patches/hanoi.safetensors")[0])),
    ("hanoi + rule 110 patches", lambda: (P.apply(model, P.load("patches/hanoi.safetensors")[0]), P.apply(model, P.load("patches/rule110.safetensors")[0]))),
    ("launchable: hanoi", lambda: install_late(tok, model, progs["hanoi"], order_last, verbose=False)),
    ("launchable: hanoi + rule 110", lambda: install_late(tok, model, [(progs["hanoi"], H1), (progs["rule110"], H2)], order_last, levels=256, verbose=False)),
    ("two-stage checksum", lambda: apply_graft2(tok, model, order_last, verbose=False)),
]
summary, cont = {}, {}
for name, edit in CONDS:
    t0 = time.time()
    edit()
    lp, top, conts = passes()
    host.restore()
    kl = (base_lp.exp() * (base_lp - lp)).sum(-1)  # (chunks, PER)
    agree = (top == base_top).float().mean(1)
    summary[name] = {}
    for dom in ("prose", "code", "all"):
        m = torch.tensor([dom in ("all", d) for d in domain])
        summary[name][dom] = {"kl": kl[m].mean().item(), "kl_max": kl[m].max().item(), "agree": agree[m].mean().item(), "tokens": int(m.sum()) * chunks.shape[1], "kl_positions": int(m.sum()) * PER}
    first = [next((j for j, (a, b) in enumerate(zip(c, bc)) if a != b), 36) for c, bc in zip(conts, base_cont)]
    cont[name] = {"identical": sum(f == 36 for f in first), "of": len(first), "mean_first_difference": sum(first) / len(first)}
    s = summary[name]
    print(f"{name:<30} KL {s['all']['kl']:.4f} (prose {s['prose']['kl']:.4f}, code {s['code']['kl']:.4f})  agree {s['all']['agree']:.4f}  identical continuations {cont[name]['identical']}/{cont[name]['of']}  ({time.time() - t0:.0f}s)", flush=True)
save("cost", {"summary": summary, "continuations": cont})
