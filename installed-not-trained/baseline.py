"""How well does the unedited host compute the program? Also dumps layer-0 geometry the graft needs."""
import random
import sys
import time

import torch

from host import CLOSE, DIGIT_IDS, OPEN, layers, load, next_token_logits
from programs.checksum import checksum

random.seed(0)
t0 = time.time()
tok, model = load()
print(f"loaded {type(model).__name__} on {model.device} in {time.time()-t0:.0f}s", flush=True)
print("params", sum(p.numel() for p in model.parameters()) / 1e9, "B")
for n, p in layers(model)[0].named_parameters():
    print("  L0", n, tuple(p.shape))


def rand_digits(n):
    return "".join(random.choice("0123456789") for _ in range(n))


def acc(prompts, answers):
    lg = next_token_logits(tok, model, prompts)
    top = lg.argmax(-1)
    top_digit = lg[:, DIGIT_IDS].argmax(-1)
    exact = sum(int(t) == DIGIT_IDS[a] for t, a in zip(top, answers)) / len(answers)
    among = sum(int(t) == a for t, a in zip(top_digit, answers)) / len(answers)
    return exact, among


N = 300
cases = [rand_digits(random.randint(1, 16)) for _ in range(N)]
answers = [checksum(c) for c in cases]

# 1. the bare call syntax (meaningless to the unedited host)
p_call = [f"{OPEN}{c}{CLOSE}" for c in cases]
# 2. a natural-language few-shot prompt, the fairest shot the host gets
shots = [rand_digits(random.randint(2, 12)) for _ in range(8)]
head = "Checksum = sum of the digits, mod 10.\n" + "".join(f"digits: {s}\nchecksum: {checksum(s)}\n" for s in shots)
p_few = [head + f"digits: {c}\nchecksum:" for c in cases]
print("few-shot prompt tail:", repr(p_few[0][-60:]))
print("few-shot next-token ids for ' 3' :", tok.encode(" 3", add_special_tokens=False))

t0 = time.time()
e, a = acc(p_call, answers)
print(f"bare call      : top-1 is the right digit {e:.3f} | right digit among digits {a:.3f}")
# few-shot answer token may be ' ' then digit; score the digit among digit logits after appending a space
e, a = acc([p + " " for p in p_few], answers)
print(f"few-shot prompt: top-1 is the right digit {e:.3f} | right digit among digits {a:.3f}")
print(f"({N} cases, chance = 0.100, {time.time()-t0:.0f}s)")
