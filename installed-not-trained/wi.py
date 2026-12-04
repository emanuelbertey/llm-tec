"""Run an installed program.

  uv run python wi.py hanoi 5
  uv run python wi.py rule110 0001101111 --lines 20
  uv run python wi.py add 1011 0110

Loads the unmodified host, applies the program's patch file, types the first line of tape, and lets the model
write the rest. The result is decoded and compared with a plain-Python reference. Patches come from test_patches.py.
"""
import sys
import time

import torch

import patch as P
import registry
from host import OPEN, load
from programs import adder, hanoi, rule110

name, args = sys.argv[1], sys.argv[2:]
name = {"add": "adder"}.get(name, name)
prog = registry.programs()[name]
tok, model = load()
patch, meta = P.load(f"patches/{name}.safetensors")
P.apply(model, patch)
print(f"installed '{meta['program']}' into head {meta['head']} of {meta['base_model']} ({P.numbers(patch) / 1e6:.1f}M numbers changed)\n")

if name == "hanoi":
    n = int(args[0])
    first, budget = hanoi.initial_line(n), 10**7
elif name == "rule110":
    bits = [int(c) for c in args[0]]
    lines = int(args[args.index("--lines") + 1]) if "--lines" in args else 20
    first, budget = rule110.initial_line(bits), lines * (len(bits) + 1)
else:
    a, b = int(args[0], 2), int(args[1], 2)
    n = max(len(args[0]), len(args[1]))
    first, budget = adder.initial_line(a, b, n), 100

want = prog.encode(prog.simulate(first, budget))
head = [tok.convert_tokens_to_ids(OPEN)] + prog.encode(first)
t0 = time.time()
with torch.no_grad():
    gen = model.generate(input_ids=torch.tensor([head], device=model.device), max_new_tokens=len(want), do_sample=False, use_cache=True,
                         eos_token_id=prog.halt_id, pad_token_id=prog.halt_id)[0, len(head):].tolist()
dt = time.time() - t0
print("typed:   ", tok.decode(head[1:]))
print("written: ", tok.decode(gen)[:400] + (" ..." if len(gen) > 400 else ""))
symbols = prog.decode(gen)
print()
if name == "hanoi":
    states = [tuple(0 for _ in range(n))] + hanoi.lines_to_states(symbols, n)
    for k, s in enumerate(states if len(states) <= 40 else states[:8] + states[-4:]):
        pegs = " | ".join(f"{'ABC'[p]}: {' '.join(str(d + 1) for d in reversed(range(n)) if s[d] == p) or '-'}" for p in range(3))
        print(f"  {pegs}")
    print(f"\n{len(states) - 1} moves; legal and complete: {hanoi.is_legal_solution(states) and len(states) == 2**n}")
elif name == "rule110":
    for row in [tuple(bits)] + rule110.lines(symbols):
        print("  " + "".join(".#"[c] for c in row))
else:
    print(f"  {a:b} + {b:b} = {adder.read_sum(symbols):b}   (expected {a + b:b})")
print(f"identical to the reference, token for token: {gen == want}   ({len(gen)} tokens, {len(gen) / dt:.1f} per second)")
