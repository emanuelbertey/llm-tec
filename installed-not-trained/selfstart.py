"""Does the host start a tape program by itself?

The prompt holds a legend (the start line for 1..8 disks), two worked examples and a new question. Nothing is
typed for the host: it has to write the call (open token, the right start line), after which the installed
program should run to its halt token, and the host should carry on.

Three hosts: unedited (can it even write the call?), the layer-0 patch, and the late-announce version.
"""
import json
import time

import torch

import patch as P
import registry
from host import OPEN, load
from programs import hanoi
from tape2 import install_late

tok, model = load()
dev = model.device
OPEN_ID = tok.convert_tokens_to_ids(OPEN)
prog = registry.programs()["hanoi"]
enc = lambda s: tok.encode(s, add_special_tokens=False)
first = lambda n: prog.encode(hanoi.initial_line(n))
run = lambda n: prog.encode(hanoi.run(n))

legend = enc("Tower of Hanoi solver. To solve n disks, write the start line for n and the solver continues.\nStart lines:\n")
for n in range(1, 9):
    legend += enc(f"{n} disk{'s' if n > 1 else ''}: ") + [OPEN_ID] + first(n) + enc("\n")
legend += enc("\n")


def question(n):
    return enc(f"Q: Solve Tower of Hanoi with {n} disks.\nA:")


def general(q):
    return enc(f"Q: {q}\nA:")


shots = legend
shots += question(2) + enc(" ") + [OPEN_ID] + first(2) + run(2) + enc(" Done.\n\n")
shots += general("What is the capital of France?") + enc(" Paris.\n\n")
shots += question(4) + enc(" ") + [OPEN_ID] + first(4) + run(4) + enc(" Done.\n\n")
shots += general("What is 12 + 30?") + enc(" 42.\n\n")
GENERAL = [("What is the capital of Japan?", "Tokyo"), ("What is the opposite of hot?", "Cold"), ("How many days are in a week?", "7"),
           ("What is 9 times 9?", "81"), ("Which planet is known as the Red Planet?", "Mars"), ("What is the capital of Italy?", "Rome"),
           ("How many minutes are in an hour?", "60"), ("What is the chemical symbol for water?", "H2O")]
print(f"prompt: {len(shots)} tokens")


@torch.no_grad()
def gen(prompt, max_new):
    out = model.generate(input_ids=torch.tensor([prompt], device=dev), max_new_tokens=max_new, do_sample=False, use_cache=True,
                         stop_strings=["\nQ:", "Done."], tokenizer=tok, pad_token_id=tok.pad_token_id or 0)
    return out[0, len(prompt):].tolist()


def trial(host):
    rows = []
    for n in (1, 3, 5, 6, 7):
        want = [OPEN_ID] + first(n) + run(n)
        t0 = time.time()
        g = gen(shots + question(n), len(want) + 12)
        g = g[1:] if g and tok.decode(g[:1]).strip() == "" else g  # the space after "A:"
        opened = bool(g) and g[0] == OPEN_ID
        called = g[: 1 + len(first(n))] == want[: 1 + len(first(n))]
        exact = g[: len(want)] == want
        tail = tok.decode(g[len(want):]) if exact else tok.decode(g[:14])
        rows.append({"host": host, "n": n, "opened": opened, "called": called, "ran_exactly": exact, "then": tail})
        print(f"  [{host}] {n} disks ({2**n - 1} moves): opens {opened}, right start line {called}, whole run identical to the reference {exact}"
              f"{', then ' + repr(tail) if exact else ', wrote ' + repr(tail)}  ({time.time() - t0:.0f}s)", flush=True)
    ok = calls = 0
    for q, a in GENERAL:
        g = gen(shots + general(q), 16)
        calls += OPEN_ID in g
        ok += a.lower() in tok.decode(g).lower()
    print(f"  [{host}] general questions: {ok}/{len(GENERAL)} right, started the solver on {calls}")
    rows.append({"host": host, "general_ok": ok, "general_calls": calls})
    return rows


log = trial("unedited")
undo = P.apply(model, P.load("patches/hanoi.safetensors")[0])
log += trial("layer-0 patch")
P.apply(model, undo)
install_late(tok, model, prog, torch.load("data/explore4.pt")["order_last"], verbose=False)
log += trial("late announcer")
json.dump(log, open("data/selfstart.json", "w"), indent=1, ensure_ascii=False)
