"""The launchable build, completed: every program on it, two programs on one announcer, as a file that installs on
an unmodified model and uninstalls, and stored at half precision."""
import os
import random
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

import registry
from host import OPEN, load
from nightlib import SMOKE, State, fresh, late_tensors, save
from programs import adder, hanoi, rule110
from tape2 import apply_late, export_late, install_late, remove_late

random.seed(9)
out = {}
tok, model = load()
dev = model.device
OPEN_ID = tok.convert_tokens_to_ids(OPEN)
P = registry.programs()
ex = torch.load("data/explore.pt")
order_last = torch.load("data/explore4.pt")["order_last"]
H1, H2 = ex["head_kl"][0][1], ex["head_kl"][1][1]
text = ex["text"].to(dev)


@torch.no_grad()
def tf(prog, first_lines, max_tokens):
    groups = {}
    for fl in first_lines:
        head, want = [OPEN_ID] + prog.encode(fl), prog.encode(prog.simulate(fl, max_tokens))
        groups.setdefault((len(head), len(want)), []).append((head, want))
    ok = total = 0
    margin = 1e9
    for (lh, lw), items in groups.items():
        for i in range(0, len(items), 32):
            chunk = items[i : i + 32]
            lg = model(input_ids=torch.tensor([h + w for h, w in chunk], device=dev)).logits[:, lh - 1 : lh - 1 + lw].float().cpu()
            top2 = lg.topk(2, -1)
            ok += (top2.indices[..., 0] == torch.tensor([w for _, w in chunk])).sum().item()
            total += lw * len(chunk)
            margin = min(margin, (top2.values[..., 0] - top2.values[..., 1]).min().item())
    return {"exact": ok, "of": total, "margin": round(margin, 1)}


def hanoi_lines(nmax):
    return [hanoi.initial_line(n) for n in range(1, nmax + 1)]


def rule_lines(k):
    return [rule110.initial_line([random.randint(0, 1) for _ in range(n)]) for n in range(1, 11) for _ in range(k)]


def adder_lines(k):
    return [adder.initial_line(a, b, 3) for a in range(8) for b in range(8)] + [adder.initial_line(random.randrange(2**n), random.randrange(2**n), n) for n in range(1, 11) for _ in range(k)]


@torch.no_grad()
def kl_text(base):
    lp = F.log_softmax(model(input_ids=text).logits.float(), -1).cpu()
    return {"kl": (base.exp() * (base - lp)).sum(-1).mean().item(), "agree": (lp.argmax(-1) == base.argmax(-1)).float().mean().item()}


with torch.no_grad():
    base = F.log_softmax(model(input_ids=text).logits.float(), -1).cpu()
host = State(late_tensors(model))
NH, NR, NA = (4, 1, 2) if SMOKE else (7, 4, 40)

# 1. two programs on one announcer
t0 = time.time()
info = install_late(tok, model, [(P["hanoi"], H1), (P["rule110"], H2)], order_last, levels=256)
out["hanoi + rule 110, one announcer"] = {"hanoi": tf(P["hanoi"], hanoi_lines(NH), 10**6), "rule110": tf(P["rule110"], [l for l in rule_lines(NR)], 40 * 11), **kl_text(base)}
print("1.", out["hanoi + rule 110, one announcer"], f"({time.time() - t0:.0f}s)", flush=True)

# 2. the build as a file: export, uninstall, install from the file on the restored model
pack = export_late(model, info)
os.makedirs("patches", exist_ok=True)
save_file({k: v.contiguous() for k, v in pack.items()}, "patches/launchable_hanoi_rule110.safetensors")
size = os.path.getsize("patches/launchable_hanoi_rule110.safetensors") / 1e6
host.restore()
undo = apply_late(model, load_file("patches/launchable_hanoi_rule110.safetensors"))
from_file = {"hanoi": tf(P["hanoi"], hanoi_lines(min(NH, 5)), 10**6), "rule110": tf(P["rule110"], rule_lines(1), 20 * 11)}
remove_late(model, undo)
diffs = [(t.detach().cpu() - s).abs().max().item() for t, s in zip(host.tensors, host.saved)]
same = sum(torch.equal(t.detach().cpu(), s) for t, s in zip(host.tensors, host.saved))
out["as a file"] = {"megabytes": round(size, 1), "installed from file": from_file, "after uninstall": {"tensors bit-identical": same, "of": len(diffs), "largest difference": max(diffs), **kl_text(base)}}
print("2.", out["as a file"], flush=True)
host.restore()

# 3. the adder on the launchable build
install_late(tok, model, [(P["adder"], H2)], order_last, levels=128)
out["adder"] = {**tf(P["adder"], adder_lines(NA), 100), **kl_text(base)}
print("3.", out["adder"], flush=True)
host.restore()

# 4. Hanoi alone, then every touched tensor rounded to half precision
install_late(tok, model, P["hanoi"], order_last)
out["hanoi alone"] = {**tf(P["hanoi"], hanoi_lines(NH), 10**6), **kl_text(base)}
with torch.no_grad():
    for t in late_tensors(model):
        t.copy_(t.to(torch.bfloat16).to(t.dtype))
out["hanoi alone, stored at half precision"] = tf(P["hanoi"], hanoi_lines(min(NH, 5)), 10**6)
print("4.", out["hanoi alone"], out["hanoi alone, stored at half precision"], flush=True)
save("late_build", out)
