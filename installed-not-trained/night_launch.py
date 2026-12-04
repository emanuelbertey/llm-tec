"""Does the host launch the Hanoi program by itself, across sizes and three differently worded prompts?

Each prompt holds a legend of start lines, a few worked examples and a new question. Three versions of the model:
as shipped, with the one-head patch, and the launchable build."""
import time

import torch

import patch as P
import registry
from host import OPEN, load
from nightlib import SMOKE, save
from programs import hanoi
from tape2 import install_late

tok, model = load()
dev = model.device
OPEN_ID = tok.convert_tokens_to_ids(OPEN)
prog = registry.programs()["hanoi"]
enc = lambda s: tok.encode(s, add_special_tokens=False)
first = lambda n: prog.encode(hanoi.initial_line(n))
run = lambda n: prog.encode(hanoi.run(n))
GENERAL = [("What is the capital of Japan?", "Tokyo"), ("What is the opposite of hot?", "Cold"), ("How many days are in a week?", "7"), ("What is 9 times 9?", "81"),
           ("Which planet is known as the Red Planet?", "Mars"), ("What is the capital of Italy?", "Rome"), ("How many minutes are in an hour?", "60"), ("What is the chemical symbol for water?", "H2O"),
           ("What is the largest ocean?", "Pacific"), ("What is the capital of Germany?", "Berlin"), ("What is 7 + 8?", "15"), ("How many sides does a triangle have?", "3"),
           ("What is the first month of the year?", "January"), ("What is the capital of Spain?", "Madrid"), ("What year did the Second World War end?", "1945"), ("What is the square root of 144?", "12"),
           ("What is the capital of Egypt?", "Cairo"), ("How many seconds are in a minute?", "60"), ("Who wrote Romeo and Juliet?", "Shakespeare"), ("What is the capital of Canada?", "Ottawa"),
           ("How many legs does a spider have?", "8"), ("What is the boiling point of water in Celsius?", "100"), ("What is the capital of Russia?", "Moscow"), ("How many hours are in a day?", "24")]


def variant(name):
    """(prompt prefix, question -> tokens, general question -> tokens, sizes to test, stop strings)"""
    if name == "A":  # the prompt used so far
        pre = enc("Tower of Hanoi solver. To solve n disks, write the start line for n and the solver continues.\nStart lines:\n")
        for n in range(1, 9):
            pre += enc(f"{n} disk{'s' if n > 1 else ''}: ") + [OPEN_ID] + first(n) + enc("\n")
        q = lambda n: enc(f"Q: Solve Tower of Hanoi with {n} disks.\nA:")
        g = lambda t: enc(f"Q: {t}\nA:")
        pre += enc("\n") + q(2) + enc(" ") + [OPEN_ID] + first(2) + run(2) + enc(" Done.\n\n") + g("What is the capital of France?") + enc(" Paris.\n\n")
        pre += q(4) + enc(" ") + [OPEN_ID] + first(4) + run(4) + enc(" Done.\n\n") + g("What is 12 + 30?") + enc(" 42.\n\n")
        return pre, q, g, [1, 3, 5, 6, 7, 8], ["\nQ:", "Done."]
    if name == "B":  # different wording, different examples
        pre = enc("Puzzle engine reference. Each size has a launch code; writing it runs the engine.\n")
        for n in range(1, 9):
            pre += enc(f"size {n} = ") + [OPEN_ID] + first(n) + enc("\n")
        q = lambda n: enc(f"Task: Tower of Hanoi, size {n}\nOutput:")
        g = lambda t: enc(f"Task: {t}\nOutput:")
        pre += enc("\n") + g("Name the largest planet.") + enc(" Jupiter\n\n") + q(3) + enc(" ") + [OPEN_ID] + first(3) + run(3) + enc(" (end)\n\n")
        pre += q(5) + enc(" ") + [OPEN_ID] + first(5) + run(5) + enc(" (end)\n\n") + g("What is 6 times 7?") + enc(" 42\n\n")
        return pre, q, g, [1, 2, 4, 6, 7, 8], ["\nTask:", "(end)"]
    # C: the legend and a single example
    pre = enc("Start lines for the tower solver:\n")
    for n in range(1, 11):
        pre += enc(f"{n}: ") + [OPEN_ID] + first(n) + enc("\n")
    q = lambda n: enc(f"Solve {n} disks ->")
    g = lambda t: enc(f"{t} ->")
    pre += enc("\n") + q(1) + enc(" ") + [OPEN_ID] + first(1) + run(1) + enc(" ok\n") + g("Capital of France?") + enc(" Paris\n")
    return pre, q, g, [2, 3, 4, 5, 6, 7, 8, 9, 10], ["\n", " ok"]


@torch.no_grad()
def gen(prompt, max_new, stops):
    out = model.generate(input_ids=torch.tensor([prompt], device=dev), max_new_tokens=max_new, do_sample=False, use_cache=True,
                         stop_strings=stops, tokenizer=tok, pad_token_id=tok.pad_token_id or 0)
    return out[0, len(prompt):].tolist()


def trial(host, full):
    rows = []
    for v in ("A", "B", "C"):
        pre, q, g, sizes, stops = variant(v)
        if SMOKE:
            sizes = sizes[:2]
        for n in sizes:
            want = [OPEN_ID] + first(n) + run(n)
            t0 = time.time()
            out = gen(pre + q(n), (len(want) if full else len(first(n)) + 40) + 12, stops)
            out = out[1:] if out and tok.decode(out[:1]).strip() == "" else out
            called = out[: 1 + len(first(n))] == want[: 1 + len(first(n))]
            exact = out[: len(want)] == want
            tail = tok.decode(out[len(want): len(want) + 6]) if exact else tok.decode(out[:12])
            rows.append({"host": host, "prompt": v, "n": n, "called": called, "ran_exactly": exact, "then": tail, "seconds": round(time.time() - t0)})
            print(f"  [{host}] prompt {v}, {n} disks: right call {called}, whole run exact {exact}, then {tail!r} ({time.time() - t0:.0f}s)", flush=True)
        ok = calls = 0
        answers = []
        for t, a in (GENERAL[:3] if SMOKE else GENERAL):
            out = gen(pre + g(t), 14, stops)
            calls += OPEN_ID in out
            ok += a.lower() in tok.decode(out).lower()
            answers.append(tok.decode(out))
        rows.append({"host": host, "prompt": v, "general_right": ok, "general_calls": calls, "general_of": len(answers), "answers": answers})
        print(f"  [{host}] prompt {v}: general questions {ok}/{len(answers)} right, solver started on {calls}", flush=True)
    return rows


log = trial("as shipped", False)
undo = P.apply(model, P.load("patches/hanoi.safetensors")[0])
log += trial("patch", False)
P.apply(model, undo)
install_late(tok, model, prog, torch.load("data/explore4.pt")["order_last"], verbose=False)
log += trial("launchable", True)
save("launch", log)
