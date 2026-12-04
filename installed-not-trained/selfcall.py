"""Can the host call the installed program by itself?

The host is shown a few worked examples (no weight change, no gradients) and then generates freely.
Nothing is typed for it: it has to open the call, copy the argument, close the call, and then use the
digit the installed program puts next.

Tasks
  direct     "What is the check digit of N?"
  validate   "Is the code N valid?"  (last digit must equal the checksum of the rest: the host has to split
             the code, call the program on the body, compare, and answer)
  route      checksum questions mixed with unrelated ones: does it call only when it should?

Arms
  plain      unedited host, examples give the answer directly
  steps      unedited host, examples work the sum out digit by digit (the host's best effort on its own)
  call       examples use the call syntax; run on the unedited host (control) and on the edited host
"""
import json
import random
import re
import sys
import time

import torch

from graft import apply_graft
from host import CLOSE, OPEN, load
from programs.checksum import checksum

SMOKE = "--smoke" in sys.argv
N = 6 if SMOKE else 60
random.seed(11)
rd = lambda n: "".join(random.choice("0123456789") for _ in range(n))
CALL_RE = re.compile(re.escape(OPEN) + r"(\d*)" + re.escape(CLOSE) + r"(\d?)")


# ---------------------------------------------------------------- prompts
def direct_answer(n, arm):
    c = checksum(n)
    if arm == "plain":
        return f"The check digit is {c}."
    if arm == "steps":
        return f"{' + '.join(n)} = {sum(map(int, n))}, and {sum(map(int, n))} mod 10 = {c}. The check digit is {c}."
    return f"{OPEN}{n}{CLOSE}{c}. The check digit is {c}."


def validate_answer(code, arm):
    body, last = code[:-1], code[-1]
    c = checksum(body)
    verdict = "valid" if int(last) == c else "not valid"
    if arm == "plain":
        return f"The code is {verdict}."
    if arm == "steps":
        s = sum(map(int, body))
        return f"{' + '.join(body)} = {s}, and {s} mod 10 = {c}. The last digit is {last}, so the code is {verdict}."
    return f"{OPEN}{body}{CLOSE}{c}. The last digit is {last}, so the code is {verdict}."


def make_code(n_body, valid):
    body = rd(n_body)
    c = checksum(body)
    last = c if valid else random.choice([d for d in range(10) if d != c])
    return f"{body}{last}"


DIRECT_HEAD = "The check digit of a number is the sum of its digits modulo 10.\n\n"
VALID_HEAD = "A code is valid when its last digit equals the sum of its other digits modulo 10.\n\n"
dq = lambda n: f"Q: What is the check digit of {n}?\nA:"
vq = lambda code: f"Q: Is the code {code} valid?\nA:"

shot_numbers = [rd(k) for k in (5, 12, 3, 16, 8, 10)]
shot_codes = [make_code(k, v) for k, v in ((5, True), (11, False), (3, False), (15, True), (8, True), (9, False))]
GENERAL = [
    ("What is the capital of France?", "Paris"), ("What colour is the sky on a clear day?", "Blue"),
    ("What is 12 + 30?", "42"), ("How many days are in a week?", "7"),
    ("What is the opposite of hot?", "Cold"), ("What is the capital of Japan?", "Tokyo"),
    ("What is 9 times 9?", "81"), ("Which planet is known as the Red Planet?", "Mars"),
    ("What is the capital of Italy?", "Rome"), ("How many minutes are in an hour?", "60"),
    ("What is 100 minus 1?", "99"), ("What is the chemical symbol for water?", "H2O"),
    ("What is the largest ocean?", "Pacific"), ("What is the capital of Germany?", "Berlin"),
    ("What is 7 + 8?", "15"), ("How many sides does a triangle have?", "3"),
    ("What is the first month of the year?", "January"), ("What is the capital of Spain?", "Madrid"),
    ("What is 2 to the power of 10?", "1024"), ("What year did the Second World War end?", "1945"),
    ("What is the square root of 144?", "12"), ("What is the capital of Egypt?", "Cairo"),
    ("How many seconds are in a minute?", "60"), ("What is 250 + 250?", "500"),
    ("Who wrote Romeo and Juliet?", "Shakespeare"), ("What is the capital of Canada?", "Ottawa"),
    ("How many legs does a spider have?", "8"), ("What is 1000 divided by 8?", "125"),
    ("What is the boiling point of water in Celsius?", "100"), ("What is the capital of Russia?", "Moscow"),
    ("What is 31 + 31?", "62"), ("How many hours are in a day?", "24"),
    ("What is the freezing point of water in Celsius?", "0"), ("What is the capital of China?", "Beijing"),
]
ROUTE_SHOTS, ROUTE_TEST = GENERAL[:4], GENERAL[4:]


def direct_prompt(n, arm):
    return DIRECT_HEAD + "".join(f"{dq(s)} {direct_answer(s, arm)}\n\n" for s in shot_numbers) + dq(n)


def validate_prompt(code, arm):
    return VALID_HEAD + "".join(f"{vq(s)} {validate_answer(s, arm)}\n\n" for s in shot_codes) + vq(code)


def route_prompt(question):
    shots = []
    for i in range(4):
        shots.append(f"{dq(shot_numbers[i])} {direct_answer(shot_numbers[i], 'call')}\n\n")
        shots.append(f"Q: {ROUTE_SHOTS[i][0]}\nA: {ROUTE_SHOTS[i][1]}.\n\n")
    return "Answer each question. " + DIRECT_HEAD + "".join(shots) + question


# ---------------------------------------------------------------- generation
@torch.no_grad()
def generate(tok, model, prompts, max_new):
    """Greedy continuation of each prompt up to the first newline. Batches share a token length (no padding)."""
    out = [None] * len(prompts)
    enc = [tok.encode(p, add_special_tokens=False) for p in prompts]
    by_len = {}
    for i, e in enumerate(enc):
        by_len.setdefault(len(e), []).append(i)
    for L, idxs in by_len.items():
        for j in range(0, len(idxs), 8):
            chunk = idxs[j : j + 8]
            ids = torch.tensor([enc[i] for i in chunk], device=model.device)
            gen = model.generate(input_ids=ids, max_new_tokens=max_new, do_sample=False, use_cache=True,
                                 stop_strings=["\n"], tokenizer=tok, pad_token_id=tok.pad_token_id or 0)
            for i, g in zip(chunk, gen):
                text = tok.decode(g[L:], skip_special_tokens=False)
                out[i] = text.split("\n")[0].strip()
    return out


def grade_direct(n, text, arm):
    m = re.search(r"check digit is (\d)", text)
    r = {"final_ok": bool(m) and int(m.group(1)) == checksum(n)}
    if arm == "call":
        c = CALL_RE.search(text)
        r["called"] = bool(c)
        r["arg_ok"] = bool(c) and c.group(1) == n
        r["result_ok"] = bool(c) and c.group(1).isdigit() and c.group(2) == str(checksum(c.group(1)))
    return r


def grade_validate(code, text, arm):
    body, last = code[:-1], code[-1]
    truth = int(last) == checksum(body)
    m = re.search(r"code is (not valid|valid)", text)
    r = {"final_ok": bool(m) and (m.group(1) == "valid") == truth}
    if arm == "call":
        c = CALL_RE.search(text)
        r["called"] = bool(c)
        r["arg_ok"] = bool(c) and c.group(1) == body
        r["result_ok"] = bool(c) and c.group(1).isdigit() and c.group(2) == str(checksum(c.group(1)))
    return r


def report(name, rows):
    keys = [k for k in ("called", "arg_ok", "result_ok", "final_ok") if k in rows[0]]
    stats = {k: sum(r[k] for r in rows) for k in keys}
    print(f"{name:<40} n={len(rows):<4} " + "  ".join(f"{k} {v}/{len(rows)}" for k, v in stats.items()), flush=True)
    return stats


# ---------------------------------------------------------------- run
numbers = [rd(2 + i % 15) for i in range(N)]  # lengths 2..16
codes = [make_code(2 + i % 14, i % 2 == 0) for i in range(N)]  # body 2..15, half valid
route_qs = [("sum", dq(n), n) for n in numbers[: (4 if SMOKE else 30)]] + [("general", f"Q: {q}\nA:", a) for q, a in (ROUTE_TEST[:4] if SMOKE else ROUTE_TEST)]

tok, model = load()
results, log = {}, []


def run_arm(host, task, arm):
    t0 = time.time()
    if task == "direct":
        prompts, items, grade = [direct_prompt(n, arm) for n in numbers], numbers, grade_direct
    else:
        prompts, items, grade = [validate_prompt(c, arm) for c in codes], codes, grade_validate
    texts = generate(tok, model, prompts, 110 if arm == "steps" else 48)
    rows = [grade(x, t, arm) for x, t in zip(items, texts)]
    for x, t, r in zip(items, texts, rows):
        log.append({"host": host, "task": task, "arm": arm, "input": x, "output": t, **r})
    results[f"{host}/{task}/{arm}"] = report(f"{host:<9} {task:<9} {arm}", rows)
    if SMOKE:
        for x, t in list(zip(items, texts))[:3]:
            print(f"      {x} -> {t!r}")
    print(f"      ({time.time()-t0:.0f}s)", flush=True)


def run_route(host):
    t0 = time.time()
    texts = generate(tok, model, [route_prompt(q) for _, q, _ in route_qs], 48)
    for kind in ("sum", "general"):
        rows = []
        for (k, q, a), t in zip(route_qs, texts):
            if k != kind:
                continue
            called = bool(CALL_RE.search(t)) or OPEN in t
            ok = grade_direct(a, t, "call")["final_ok"] if k == "sum" else a.lower() in t.lower()
            rows.append({"called": called, "final_ok": ok})
            log.append({"host": host, "task": "route", "arm": kind, "input": q.split("\n")[0], "output": t, "called": called, "final_ok": ok})
        results[f"{host}/route/{kind}"] = report(f"{host:<9} route     {kind} questions", rows)
    if SMOKE:
        for (k, q, a), t in zip(route_qs, texts):
            print(f"      {q.splitlines()[0]} -> {t!r}")
    print(f"      ({time.time()-t0:.0f}s)", flush=True)


if SMOKE:
    print(tok.convert_ids_to_tokens(tok.encode(f" of 48213?\nA: {OPEN}48213{CLOSE}8. The", add_special_tokens=False)))

if "--edited-only" not in sys.argv:
    for task in ("direct", "validate"):
        for arm in ("plain", "steps", "call"):
            run_arm("unedited", task, arm)
    run_route("unedited")

ex = torch.load("data/explore.pt")
if "--graft2" in sys.argv:
    from graft2 import apply_graft2
    apply_graft2(tok, model, torch.load("data/explore4.pt")["order_last"], verbose=False)
else:
    apply_graft(tok, model, ex["neuron_order"], ex["m2hat"], torch.load("data/close_dir.pt")["c_dir"] if "--close-mix" in sys.argv else None, verbose=False)
for task in ("direct", "validate"):
    run_arm("edited", task, "call")
run_route("edited")

if not SMOKE:
    out = "data/selfcall_graft2.json" if "--graft2" in sys.argv else "data/selfcall.json"
    json.dump({"results": results, "log": log}, open(out, "w"), indent=1)
    print("saved", out)
