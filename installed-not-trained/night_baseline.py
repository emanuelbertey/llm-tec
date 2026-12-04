"""A firmer baseline for the unmodified host on Tower of Hanoi: more sizes and several sampled attempts each."""
import time

import torch
from transformers import StoppingCriteriaList

import baseline_hanoi as B
from host import load
from nightlib import SMOKE, save

tok, model = load()
torch.manual_seed(0)
rows = []


@torch.no_grad()
def attempt(shots_sizes, n, sample):
    shots = "".join(B.worked(k, "moves") for k in shots_sizes)
    ids = tok.encode(shots + B.worked(n, "moves").split("\n")[0] + "\n", add_special_tokens=False)
    kw = dict(do_sample=True, temperature=0.7, top_p=0.95) if sample else dict(do_sample=False)
    gen = model.generate(input_ids=torch.tensor([ids], device=model.device), max_new_tokens=(2**n - 1) * 12 + 30, use_cache=True, pad_token_id=tok.pad_token_id or 0,
                         stopping_criteria=StoppingCriteriaList([B.StopOnErrorOrDone(tok, n, len(ids))]), **kw)
    text = tok.decode(gen[0, len(ids):])
    return B.replay(n, text) + (B.reached_goal(n, text),)


plan = [((1, 2, 3), 4, 5), ((1, 2, 3, 4), 5, 5), ((1, 2, 3, 4), 6, 5), ((1, 2, 3, 4), 7, 3)]
if SMOKE:
    plan = [((1, 2, 3), 4, 1)]
for shots_sizes, n, samples in plan:
    for s in range(samples + 1):
        t0 = time.time()
        legal, solved, reached = attempt(shots_sizes, n, sample=s > 0)
        rows.append({"examples": list(shots_sizes), "n": n, "kind": "greedy" if s == 0 else "sampled", "legal": legal, "needed": 2**n - 1, "solved": solved, "reached_goal": reached})
        print(f"{n} disks (examples {shots_sizes}), {'greedy' if s == 0 else 'sampled'}: {legal} legal of {2**n - 1} needed, solved and stopped {solved}, reached the goal {reached} ({time.time() - t0:.0f}s)", flush=True)
save("baseline", rows)
