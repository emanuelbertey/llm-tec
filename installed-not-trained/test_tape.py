"""Tower of Hanoi on the installed tape machine, checked against the reference recursion.

  python test_tape.py [--tf 8] [--free 3,6,8]
--tf N    teacher-forced check for 1..N disks: the whole correct tape goes in at once and every next-token
          prediction is compared with the tape (every step of the program, in one forward pass)
--free    disks to solve by free-running generation: the model gets only the first line and writes the rest itself
"""
import sys
import time

import torch
import torch.nn.functional as F

from host import OPEN, load
from programs import hanoi
from tape import Program, install


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


TF_MAX = int(arg("--tf", "8"))
FREE = [int(x) for x in arg("--free", "3,6,8").split(",") if x]

tok, model = load()
ex = torch.load("data/explore.pt")
text = ex["text"].to(model.device)
with torch.no_grad():
    base_logp = F.log_softmax(model(input_ids=text).logits.float(), -1).cpu()

alphabet = torch.load("data/tape_tokens.pt")
tokens = {}
per_column = {}
for col, sym, carry in hanoi.cells():
    k = per_column.get(col, 0)
    tokens[(col, sym, carry)] = alphabet["columns"][col - 1][k]  # column j writes in script j
    per_column[col] = k + 1
prog = Program("tower of hanoi", tokens, hanoi.reads, hanoi.step, alphabet["halt"])

# the program itself, before any model is involved: does the table solve the puzzle?
for n in range(1, 11):
    states = [tuple(0 for _ in range(n))] + hanoi.lines_to_states(hanoi.run(n), n)
    assert states == hanoi.reference_states(n) and hanoi.is_legal_solution(states), n
print("program table, run in plain Python: matches the reference recursion for 1..10 disks")

install(tok, model, prog)
OPEN_ID = tok.convert_tokens_to_ids(OPEN)
PREFIXES = ["", "Tower of Hanoi, solved step by step:\n", "def f(x):\n    return x + 1\n\n"]


def call(n, prefix=""):
    return tok.encode(prefix, add_special_tokens=False) + [OPEN_ID] + prog.encode(hanoi.initial_line(n))


print("\nwhat a tape looks like (3 disks):", tok.decode(call(3)[1:] + prog.encode(hanoi.run(3))))

# ---- teacher-forced: every step of the program in one forward pass
print("\nteacher-forced, every step compared with the reference tape:")
total_bad = 0
for n in range(1, TF_MAX + 1):
    want = prog.encode(hanoi.run(n))
    for prefix in PREFIXES if n <= 6 else PREFIXES[:1]:
        head = call(n, prefix)
        ids = torch.tensor([head + want], device=model.device)
        t0 = time.time()
        with torch.no_grad():
            lg = model(input_ids=ids).logits[0].float().cpu()
        pred = lg[len(head) - 1 : -1]  # predictions for each written token, starting at the end of the first line
        top2 = pred.topk(2, -1)
        ok = top2.indices[:, 0] == torch.tensor(want)
        total_bad += (~ok).sum().item()
        print(f"  {n:2d} disks, {2**n - 1:4d} moves, prefix {prefix[:14]!r:<18} {ok.sum().item():>5}/{len(want):<5} steps exact, "
              f"smallest margin {(top2.values[:, 0] - top2.values[:, 1]).min():.1f} logits ({time.time() - t0:.0f}s)", flush=True)
print("TOTAL WRONG STEPS", total_bad)

# ---- free-running: the model writes the tape itself
print("\nfree-running generation from the first line only:")
for n in FREE:
    head, want = call(n), prog.encode(hanoi.run(n))
    t0 = time.time()
    with torch.no_grad():
        gen = model.generate(input_ids=torch.tensor([head], device=model.device), max_new_tokens=len(want) + 16, do_sample=False,
                             use_cache=True, eos_token_id=prog.halt_id, pad_token_id=prog.halt_id)[0, len(head):].tolist()
    dt = time.time() - t0
    symbols = [None if t == prog.halt_id else prog.id_to_symbol.get(t, "?") for t in gen]
    states = [tuple(0 for _ in range(n))] + (hanoi.lines_to_states(symbols, n) if "?" not in symbols else [])
    same = gen == want
    print(f"  {n:2d} disks: wrote {len(gen)} tokens in {dt:.0f}s ({len(gen) / dt:.1f} tok/s); identical to the reference tape: {same}; "
          f"halted: {gen[-1] == prog.halt_id}; legal and complete solution ({len(states) - 1} moves): {hanoi.is_legal_solution(states) and len(states) == 2**n}", flush=True)

# ---- collateral on ordinary text
with torch.no_grad():
    lp = F.log_softmax(model(input_ids=text).logits.float(), -1).cpu()
kl = (base_logp.exp() * (base_logp - lp)).sum(-1)
agree = (lp.argmax(-1) == base_logp.argmax(-1)).float().mean().item()
print(f"\ncollateral on {text.numel()} ordinary tokens: mean KL {kl.mean():.4f}, max KL {kl.max():.3f}, top-1 agreement {agree:.4f}")
print(f"  (just deleting the head costs KL {ex['head_kl'][0][0]:.4f}, agreement {ex['head_kl'][0][2]:.4f})")
