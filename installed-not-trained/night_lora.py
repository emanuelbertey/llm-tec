"""A fine-tuning baseline (this arm uses gradients; nothing else in the project does).

Low-rank adapters on every layer's MLP are trained on the full Tower of Hanoi solutions for 1 to 6 disks, in the
same move-list format as the prompting baseline, then asked for 3, 5 and 6 disks (seen) and 7 and 8 (never seen)."""
import math
import time

import torch
import torch.nn as nn
from transformers import StoppingCriteriaList

import baseline_hanoi as B
from host import layers, load
from nightlib import SMOKE, save

STEPS, RANK, LR = (4, 8, 2e-4) if SMOKE else (360, 8, 2e-4)
TRAIN = (1, 2, 3) if SMOKE else (1, 2, 3, 4, 5, 6)
tok, model = load()
dev = model.device
torch.manual_seed(0)


class LoRA(nn.Module):
    def __init__(self, base, r):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=dev) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))

    def forward(self, x):
        return self.base(x) + (x @ self.A.T) @ self.B.T


params = []
for layer in layers(model):
    for name in ("up_proj", "down_proj"):
        w = LoRA(getattr(layer.mlp, name), RANK)
        setattr(layer.mlp, name, w)
        params += [w.A, w.B]
print(f"trainable numbers: {sum(p.numel() for p in params):,}", flush=True)
opt = torch.optim.AdamW(params, lr=LR)
header = lambda n: B.worked(n, "moves").split("\n")[0] + "\n"
examples = []
for n in TRAIN:
    h = tok.encode(header(n), add_special_tokens=False)
    full = tok.encode(B.worked(n, "moves").rstrip("\n") + "\n", add_special_tokens=False)
    examples.append((torch.tensor([full], device=dev), len(h)))
t0 = time.time()
losses = []
for step in range(STEPS):
    ids, hl = examples[step % len(examples)]
    logits = model(input_ids=ids).logits[0, hl - 1 : -1].float()
    loss = torch.nn.functional.cross_entropy(logits, ids[0, hl:])
    opt.zero_grad()
    loss.backward()
    opt.step()
    losses.append(loss.item())
    if step % 20 == 0 or step == STEPS - 1:
        print(f"step {step}: loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
rows = []
for n in ((3,) if SMOKE else (3, 5, 6, 7, 8)):
    ids = tok.encode(header(n), add_special_tokens=False)
    with torch.no_grad():
        gen = model.generate(input_ids=torch.tensor([ids], device=dev), max_new_tokens=(2**n - 1) * 12 + 30, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id or 0,
                             stopping_criteria=StoppingCriteriaList([B.StopOnErrorOrDone(tok, n, len(ids))]))
    text = tok.decode(gen[0, len(ids):])
    legal, solved = B.replay(n, text)
    reached = B.reached_goal(n, text)
    rows.append({"n": n, "seen in training": n in TRAIN, "legal": legal, "needed": 2**n - 1, "solved": solved, "reached_goal": reached})
    print(f"{n} disks ({'seen' if n in TRAIN else 'unseen'}): {legal} legal of {2**n - 1}, solved and stopped {solved}, reached the goal {reached}", flush=True)
save("lora", {"steps": STEPS, "rank": RANK, "trainable": sum(p.numel() for p in params), "train_sizes": list(TRAIN), "final_loss": sum(losses[-len(TRAIN):]) / len(TRAIN), "minutes": round((time.time() - t0) / 60, 1), "results": rows})
