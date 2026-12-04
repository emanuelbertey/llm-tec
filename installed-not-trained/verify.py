"""Larger differential test of the edited model against the reference program."""
import itertools
import sys
import random
import time

import torch

from graft import apply_graft
from host import CLOSE, DIGIT_IDS, OPEN, load, next_token_logits
from programs.checksum import checksum

random.seed(7)
tok, model = load()
ex = torch.load("data/explore.pt")
apply_graft(tok, model, ex["neuron_order"], ex["m2hat"], torch.load("data/close_dir.pt")["c_dir"] if "--close-mix" in sys.argv else None, verbose=False)


def run(name, cases, prefix="", clean=lambda c: c):
    t0 = time.time()
    lg = next_token_logits(tok, model, [f"{prefix}{OPEN}{c}{CLOSE}" for c in cases], batch=64)
    top2 = lg.topk(2, -1)
    bad = [(c, checksum(clean(c)), tok.decode([i[0].item()])) for c, i in zip(cases, top2.indices) if i[0].item() != DIGIT_IDS[checksum(clean(c))]]
    margin = (top2.values[:, 0] - top2.values[:, 1]).min().item()
    print(f"{name:<46} {len(cases) - len(bad):>5}/{len(cases):<5} exact  min margin {margin:5.1f}  ({time.time()-t0:.0f}s)", flush=True)
    for b in bad[:5]:
        print("    FAIL", b)
    return len(bad)


rd = lambda n: "".join(random.choice("0123456789") for _ in range(n))
exhaustive = ["".join(p) for n in (1, 2, 3) for p in itertools.product("0123456789", repeat=n)]
# one input for every reachable sum 0..144, built greedily, digits shuffled
every_sum = []
for s in range(145):
    ds, left = [], s
    while left > 0:
        d = min(9, left)
        ds.append(str(d)); left -= d
    ds += ["0"] * random.randint(0, 16 - len(ds)) if len(ds) < 16 else []
    random.shuffle(ds)
    every_sum.append("".join(ds) or "0")
rand = [rd(random.randint(1, 16)) for _ in range(4000)]
long16 = [rd(16) for _ in range(1000)]

if "--ood-only" not in sys.argv:
    bad = 0
    bad += run("exhaustive, all inputs of length 1-3", exhaustive)
    bad += run("every reachable sum 0..144", every_sum)
    bad += run("random, length 1-16", rand)
    bad += run("random, length 16", long16)
    bad += run("random, after a prose prefix", rand[:1000], "The order number was 48213 and the check digit is ")
    bad += run("random, after an earlier call", rand[:1000], f"{OPEN}99999{CLOSE}7 then ")
    print("TOTAL FAILURES", bad)

print("\nout of the defined domain (no claim made):")
if "--ood-only" not in sys.argv:
    run("length 17-24, random (sum rarely above 144)", [rd(random.randint(17, 24)) for _ in range(300)])
# sums above 144: the staircase has no steps there, so these are expected to fail
high = []
while len(high) < 80:
    c = "".join(random.choice("6789") for _ in range(random.randint(20, 24)))
    if sum(map(int, c)) > 144:
        high.append(c)
run("length 20-24 with sum above 144", high)
run("digits separated by spaces", [" ".join(rd(random.randint(2, 8))) for _ in range(150)], clean=lambda c: c.replace(" ", ""))

if "--bf16" in sys.argv:
    print("\nsame edit, model cast to its native bfloat16:", flush=True)
    model.to(torch.bfloat16)
    run("random, length 1-16 (bf16)", rand[:200])
