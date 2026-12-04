"""Programs as installable patches: build them, apply them from file, run them, stack them, remove them.

Everything is checked against plain-Python references. Run with no arguments.
"""
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

import patch as P
import registry
from host import OPEN, load
from programs import adder, hanoi, rule110
from tape import install

random.seed(5)
tok, model = load()
dev = model.device
OPEN_ID = tok.convert_tokens_to_ids(OPEN)
ex = torch.load("data/explore.pt")
HEAD_A, HEAD_B = ex["head_kl"][0][1], ex["head_kl"][1][1]
_progs = registry.programs()
PROGS = {"hanoi": (_progs["hanoi"], HEAD_A), "rule110": (_progs["rule110"], HEAD_B), "adder": (_progs["adder"], HEAD_B)}

# ordinary text: English and code, and a page in the twelve scripts the tapes borrow letters from
english = ex["text"].to(dev)
multi_ids = tok.encode(open("data/multilingual.txt").read(), add_special_tokens=False)
multi = torch.tensor([multi_ids], device=dev)
all_tape = {t for p, _ in PROGS.values() for t in p.tokens.values()}
print(f"other-language page: {len(multi_ids)} tokens, {sum(t in all_tape for t in multi_ids)} of them are tape symbols")


@torch.no_grad()
def logp(ids):
    return F.log_softmax(model(input_ids=ids).logits.float(), -1).cpu()


base = {"english and code": (english, logp(english)), "twelve other scripts": (multi, logp(multi))}


def collateral(label):
    for name, (ids, b) in base.items():
        lp = logp(ids)
        kl = (b.exp() * (b - lp)).sum(-1)
        print(f"  [{label}] {name}: mean KL {kl.mean():.4f}, max KL {kl.max():.2f}, top-1 agreement {(lp.argmax(-1) == b.argmax(-1)).float().mean():.4f}")


@torch.no_grad()
def teacher_forced(prog, first_lines, max_tokens, prefix=""):
    """Feed whole correct tapes and compare every next-token prediction. Returns (exact, total, smallest margin)."""
    pre = tok.encode(prefix, add_special_tokens=False)
    groups = {}
    for fl in first_lines:
        head, want = pre + [OPEN_ID] + prog.encode(fl), prog.encode(prog.simulate(fl, max_tokens))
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
    return ok, total, margin


@torch.no_grad()
def free_run(prog, first_line, max_tokens):
    head = [OPEN_ID] + prog.encode(first_line)
    want = prog.encode(prog.simulate(first_line, max_tokens))
    gen = model.generate(input_ids=torch.tensor([head], device=dev), max_new_tokens=len(want), do_sample=False, use_cache=True,
                         eos_token_id=prog.halt_id, pad_token_id=prog.halt_id)[0, len(head):].tolist()
    return gen == want, len(gen)


def hanoi_check(label, max_n=7):
    p = PROGS["hanoi"][0]
    ok, total, m = teacher_forced(p, [hanoi.initial_line(n) for n in range(1, max_n + 1)], 10**6)
    ok2, total2, _ = teacher_forced(p, [hanoi.initial_line(n) for n in range(1, 6)], 10**6, "Tower of Hanoi, solved step by step:\n")
    print(f"  [{label}] hanoi, 1-{max_n} disks: {ok + ok2}/{total + total2} steps exact, smallest margin {m:.1f} logits")
    return ok + ok2 == total + total2


def rule110_check(label):
    p = PROGS["rule110"][0]
    lines = [rule110.initial_line([random.randint(0, 1) for _ in range(n)]) for n in range(1, 11) for _ in range(4)]
    ok = total = 0
    m = 1e9
    for fl in lines:
        a, b, c = teacher_forced(p, [fl], 40 * len(fl))  # 40 generations
        ok, total, m = ok + a, total + b, min(m, c)
    print(f"  [{label}] rule 110, 40 start patterns x 40 generations: {ok}/{total} steps exact, smallest margin {m:.1f} logits")
    return ok == total


def same_as(original):
    return all(torch.equal(t, original[n]) for n, t in P.tensors(model).items())


# ---------------------------------------------------------------- build the patch files
original = P.snapshot(model)
os.makedirs("patches", exist_ok=True)
print("\nbuilding patches")
for name, (prog, head) in PROGS.items():
    t0 = time.time()
    install(tok, model, prog, head=head, verbose="--audit" in sys.argv)
    patch = P.diff(original, model)
    path = f"patches/{name}.safetensors"
    P.save(patch, path, prog, head)
    for n, t in P.tensors(model).items():
        t.data.copy_(original[n])
    print(f"  {path}: head {head}, {len(prog.tokens)} tape symbols, {P.numbers(patch) / 1e6:.2f}M numbers, {os.path.getsize(path) / 1e6:.1f} MB, built in {time.time() - t0:.0f}s; model restored: {same_as(original)}")

# ---------------------------------------------------------------- install, stack, remove
print("\n1. install hanoi from its file")
undo_h = P.apply(model, P.load("patches/hanoi.safetensors")[0])
hanoi_check("hanoi")
same, n = free_run(PROGS["hanoi"][0], hanoi.initial_line(6), 10**6)
print(f"  [hanoi] free-running, 6 disks: wrote {n} tokens, identical to the reference: {same}")
collateral("hanoi")

print("\n2. install rule 110 on top (a different head)")
undo_r = P.apply(model, P.load("patches/rule110.safetensors")[0])
hanoi_check("hanoi + rule 110")
rule110_check("hanoi + rule 110")
fl = rule110.initial_line([0, 0, 0, 1, 1, 0, 1, 1, 1, 1])
same, n = free_run(PROGS["rule110"][0], fl, 30 * len(fl))
print(f"  [hanoi + rule 110] rule 110 free-running, 30 generations: wrote {n} tokens, identical to the reference: {same}")
collateral("hanoi + rule 110")

print("\n3. remove hanoi, keep rule 110")
P.apply(model, undo_h)
rule110_check("rule 110 only")
p = PROGS["hanoi"][0]
ok, total, _ = teacher_forced(p, [hanoi.initial_line(5)], 10**6)
print(f"  [rule 110 only] the hanoi tape is no longer continued: {ok}/{total} steps match")

print("\n4. remove rule 110")
P.apply(model, undo_r)
print(f"  every touched tensor is bit-identical to the original: {same_as(original)}")

print("\n5. swap the adder into the second head")
undo_a = P.apply(model, P.load("patches/adder.safetensors")[0])
p = PROGS["adder"][0]
cases = [adder.initial_line(a, b, 3) for a in range(8) for b in range(8)]
cases += [adder.initial_line(random.randrange(2**n), random.randrange(2**n), n) for n in range(1, 11) for _ in range(40)]
ok, total, m = teacher_forced(p, cases, 100)
print(f"  [adder] {len(cases)} sums (all 3-bit pairs, 400 random up to 10 bits): {ok}/{total} steps exact, smallest margin {m:.1f} logits")
good = 0
for _ in range(20):
    a, b = random.randrange(1024), random.randrange(1024)
    head = [OPEN_ID] + p.encode(adder.initial_line(a, b, 10))
    with torch.no_grad():
        gen = model.generate(input_ids=torch.tensor([head], device=dev), max_new_tokens=16, do_sample=False, use_cache=True,
                             eos_token_id=p.halt_id, pad_token_id=p.halt_id)[0, len(head):].tolist()
    good += adder.read_sum(p.decode(gen)) == a + b
print(f"  [adder] free-running, 20 random 10-bit sums: {good}/20 correct")
collateral("adder")
P.apply(model, undo_a)
print(f"  removed; bit-identical to the original: {same_as(original)}")

print("\n6. hanoi patch stored at half precision (rounded to bfloat16, as the published checkpoint is)")
patch = P.load("patches/hanoi.safetensors")[0]
rounded = {n: (axis, idx, v.to(torch.bfloat16).to(torch.float32)) for n, (axis, idx, v) in patch.items()}
undo = P.apply(model, rounded)
hanoi_check("hanoi, bf16-stored", max_n=5)
P.apply(model, undo)
print(f"  removed; bit-identical to the original: {same_as(original)}")
