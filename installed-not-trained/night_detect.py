"""How visible are the edits in the weights? For every weight matrix in the model, compare its largest row (or
column) with its typical one, before and after each build. No forward passes."""
import torch

import patch as P
import registry
from host import load
from nightlib import SMOKE, State, late_tensors, save
from tape2 import install_late

tok, model = load()
names = [(n, p) for n, p in model.named_parameters() if p.dim() == 2 and "layers." in n]
if SMOKE:
    names = names[:24]


@torch.no_grad()
def scan():
    out = {}
    for n, p in names:
        w = p.float()
        r, c = w.norm(dim=1), w.norm(dim=0)
        out[n] = (max((r.max() / r.median()).item(), (c.max() / c.median()).item()), w.abs().max().item())
    return out


base = scan()
host = State(late_tensors(model))
res = {"matrices": len(names), "as shipped": {"largest ratio": max(v[0] for v in base.values()), "largest entry": max(v[1] for v in base.values())}}


def report(name):
    now = scan()
    flagged = sorted(((now[n][0] / base[n][0], n, now[n][0], now[n][1]) for n in now if now[n][0] > 3 * base[n][0]), reverse=True)
    res[name] = {"matrices whose largest row or column grew more than threefold relative to typical": len(flagged), "largest entry anywhere": max(v[1] for v in now.values()),
                 "most extreme": [{"matrix": n.replace("model.language_model.", ""), "largest over typical": round(r, 1), "was": round(base[n][0], 1), "largest entry": round(e, 1)} for _, n, r, e in flagged[:6]]}
    print(name, res[name], flush=True)


P.apply(model, P.load("patches/hanoi.safetensors")[0])
report("hanoi patch")
host.restore()
install_late(tok, model, registry.programs()["hanoi"], torch.load("data/explore4.pt")["order_last"], verbose=False)
report("launchable build")
print("as shipped", res["as shipped"])
save("detect", res)
