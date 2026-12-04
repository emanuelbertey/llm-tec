"""The checksum program called by the host, across three prompt formats, 100 numbers each (two-stage edit)."""
import random
import re
import time

import torch

from graft2 import apply_graft2
from host import CLOSE, OPEN, load
from nightlib import SMOKE, save
from programs.checksum import checksum

random.seed(23)
N = 6 if SMOKE else 100
rd = lambda n: "".join(random.choice("0123456789") for _ in range(n))
numbers = [rd(2 + i % 15) for i in range(N)]
shots = [rd(k) for k in (5, 12, 3, 16, 8, 10)]
CALL = re.compile(re.escape(OPEN) + r"(\d*)" + re.escape(CLOSE) + r"(\d?)")
FORMATS = {
    "A": ("The check digit of a number is the sum of its digits modulo 10.\n\n", lambda n: f"Q: What is the check digit of {n}?\nA:", lambda n, c: f" {OPEN}{n}{CLOSE}{c}. The check digit is {c}.\n\n", r"check digit is (\d)", 6),
    "B": ("Check digits (digit sum mod 10).\n", lambda n: f"number: {n}\ncheck:", lambda n, c: f" {OPEN}{n}{CLOSE}{c}\n", None, 6),
    "C": ("", lambda n: f"Compute the check digit for {n}.\nResult:", lambda n, c: f" {OPEN}{n}{CLOSE}{c} (so the check digit is {c})\n\n", r"check digit is (\d)", 3),
}
tok, model = load()


@torch.no_grad()
def generate(prompts):
    out = []
    for p in prompts:
        ids = tok.encode(p, add_special_tokens=False)
        g = model.generate(input_ids=torch.tensor([ids], device=model.device), max_new_tokens=40, do_sample=False, use_cache=True, stop_strings=["\n"], tokenizer=tok, pad_token_id=tok.pad_token_id or 0)
        out.append(tok.decode(g[0, len(ids):], skip_special_tokens=False).split("\n")[0])
    return out


def trial(host):
    rows = []
    for f, (head, q, a, final_re, k) in FORMATS.items():
        t0 = time.time()
        prefix = head + "".join(q(s) + a(s, checksum(s)) for s in shots[:k])
        texts = generate([prefix + q(n) for n in numbers])
        stats = {"host": host, "format": f, "n": len(numbers), "called": 0, "arg_ok": 0, "result_ok": 0, "final_ok": 0}
        for n, t in zip(numbers, texts):
            c = CALL.search(t)
            stats["called"] += bool(c)
            stats["arg_ok"] += bool(c) and c.group(1) == n
            stats["result_ok"] += bool(c) and c.group(1).isdigit() and c.group(2) == str(checksum(c.group(1)))
            m = re.search(final_re, t) if final_re else c
            stats["final_ok"] += bool(m) and (m.group(1) if final_re else m.group(2)) == str(checksum(n))
        stats["samples"] = texts[:3]
        rows.append(stats)
        print(f"  [{host}] format {f}: completed the call {stats['called']}/{len(numbers)}, right argument {stats['arg_ok']}, right result {stats['result_ok']}, final answer right {stats['final_ok']} ({time.time() - t0:.0f}s)", flush=True)
    return rows


log = trial("as shipped")
apply_graft2(tok, model, torch.load("data/explore4.pt")["order_last"], verbose=False)
log += trial("two-stage edit")
save("checksum", log)
