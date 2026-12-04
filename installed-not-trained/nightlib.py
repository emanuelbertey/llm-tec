"""Shared pieces for the overnight runs: a larger local text corpus, comparisons with the unmodified model,
and swapping between saved weight states without reloading."""
import gc
import glob
import json
import os
import random
import sys

import torch
import torch.nn.functional as F

from graft2 import writers
from host import layers, load

SMOKE = "--smoke" in sys.argv
OUT = "data/night"
os.makedirs(OUT, exist_ok=True)


def save(name, obj):
    json.dump(obj, open(f"{OUT}/{name}{'_smoke' if SMOKE else ''}.json", "w"), ensure_ascii=False, indent=1)
    print("saved", name, flush=True)


def corpus(tok, n_chunks, length=256, seed=0):
    """English prose (the Python language reference, shipped with Python) and code (PyTorch sources), in equal parts."""
    import pydoc_data.topics as topics
    rng = random.Random(seed)
    prose = "\n\n".join(topics.topics[k] for k in sorted(topics.topics))
    files = sorted(glob.glob(".venv/lib/python3.12/site-packages/torch/nn/**/*.py", recursive=True))
    rng.shuffle(files)
    code = "\n\n".join(open(f).read() for f in files[:60])
    out = {}
    for name, text in (("prose", prose), ("code", code)):
        ids = tok.encode(text, add_special_tokens=False)
        starts = rng.sample(range(0, len(ids) - length, length), n_chunks)
        out[name] = torch.tensor([ids[s : s + length] for s in starts])
    return out


def late_tensors(model):
    """Every tensor the launchable build touches."""
    Ls = layers(model)
    la = Ls[0].linear_attn
    ts = [W for layer in Ls for W in writers(layer)]
    ts += [la.in_proj_qkv.weight, la.conv1d.weight, la.in_proj_z.weight, la.in_proj_b.weight, la.in_proj_a.weight, la.dt_bias, la.A_log]
    for layer in Ls[-3:]:
        ts += [layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight]
    return ts


class State:
    """A saved copy of a set of tensors that can be written back."""

    def __init__(self, tensors):
        self.tensors = tensors
        self.saved = [t.detach().cpu().clone() for t in tensors]

    @torch.no_grad()
    def restore(self):
        for t, s in zip(self.tensors, self.saved):
            t.copy_(s.to(t.device))


@torch.no_grad()
def compare(model, ids, base_logp=None):
    """Log-probabilities for a batch; if base is given, also (sum KL, agreeing positions, positions)."""
    lp = F.log_softmax(model(input_ids=ids).logits.float(), -1)
    if base_logp is None:
        return lp
    kl = (base_logp.exp() * (base_logp - lp)).sum(-1)
    return kl.sum().item(), (lp.argmax(-1) == base_logp.argmax(-1)).sum().item(), kl.numel(), kl.max().item()


def fresh():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return load()
