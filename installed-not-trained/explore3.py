"""Reads only: what does a CLOSE position look like to layers 1..31 of the unedited host?

The edit writes a huge vector at CLOSE, which hides the token from the rest of the network. To leave the
token recognisable, the edit can write the host's own mean CLOSE residual alongside the answer. This script
reads that mean (a group mean of hidden states) and how it decodes through the final norm and unembedding.
"""
import random

import torch
import torch.nn.functional as F

from host import CLOSE, DIGIT_IDS, OPEN, layers, load

random.seed(3)
tok, model = load()
CLOSE_ID = tok.convert_tokens_to_ids(CLOSE)
rd = lambda n: "".join(random.choice("0123456789") for _ in range(n))
prefixes = ["", "The invoice number is 48213 and the check digit is ", "Q: What is the check digit of 7731?\nA: ",
            "def f(x):\n    return x + 1\n\n", "Total: 1,930.75 EUR. Ref ", "She wrote the code down twice: "]

cap = {}
hk = layers(model)[1].register_forward_pre_hook(lambda m, args: cap.__setitem__("x", args[0]))
rows = []
with torch.no_grad():
    for p in prefixes:
        for n in (1, 2, 3, 5, 8, 11, 14, 16):
            ids = torch.tensor([tok.encode(f"{p}{OPEN}{rd(n)}{CLOSE}", add_special_tokens=False)], device=model.device)
            model(input_ids=ids)
            rows.append(cap["x"][0, -1].float().cpu())
hk.remove()
R = torch.stack(rows)
mean = R.mean(0)
c_dir = mean / mean.norm()
print(f"{len(rows)} CLOSE positions; residual norm after layer 0: mean {R.norm(dim=-1).mean():.2f}; "
      f"cosine of each sample with the mean: min {F.cosine_similarity(R, mean[None]).min():.3f}")
E = model.model.embed_tokens.weight.float().cpu()
Ehat = F.normalize(E[DIGIT_IDS], dim=-1)
print(f"cosine(c_dir, E[CLOSE]) {F.cosine_similarity(c_dir, E[CLOSE_ID], dim=0):.3f}; cosine(c_dir, digit embeddings) "
      f"{(Ehat @ c_dir).min():.3f}..{(Ehat @ c_dir).max():.3f}; cosine between digit embeddings (mean off-diagonal) "
      f"{((Ehat @ Ehat.T).sum() - 10) / 90:.3f}")


@torch.no_grad()
def decode(v):  # a residual made only of v, through the final norm and the unembedding
    return model.lm_head(model.model.norm((v * 1e4).to(model.device)[None])).float().cpu()[0]


lc = decode(c_dir)
t = lc.topk(5)
print("c_dir alone decodes to:", [(tok.decode([i]), round(v.item(), 1)) for i, v in zip(t.indices.tolist(), t.values)],
      f"digit logits {lc[DIGIT_IDS].min():.1f}..{lc[DIGIT_IDS].max():.1f}")
print("mix a*c_dir + digit embedding -> worst margin of the right digit over every other token, over the ten digits")
for a in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
    worst, runner = 1e9, None
    for d in range(10):
        lg = decode(a * c_dir + Ehat[d])
        top2 = lg.topk(2)
        m = (lg[DIGIT_IDS[d]] - (top2.values[1] if top2.indices[0].item() == DIGIT_IDS[d] else top2.values[0])).item()
        if m < worst:
            worst, runner = m, tok.decode([top2.indices[1 if top2.indices[0].item() == DIGIT_IDS[d] else 0].item()])
    share = a / (a * a + 1) ** 0.5
    print(f"  a = {a:>3}: CLOSE share of the vector {share:.2f}; worst margin {worst:6.1f} logits (runner-up {runner!r})")

torch.save({"c_dir": c_dir}, "data/close_dir.pt")
print("saved data/close_dir.pt")
