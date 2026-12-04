"""Reads only: which part of the two-stage edit costs so much on ordinary text?

Each piece is removed from the unedited host on its own and the change on ordinary text is measured.
"""
import torch
import torch.nn.functional as F

from graft2 import writers
from host import layers, load

tok, model = load()
Ls = layers(model)
E = model.model.embed_tokens.weight.float().cpu()
text = torch.load("data/explore.pt")["text"].to(model.device)
ex4 = torch.load("data/explore4.pt")


@torch.no_grad()
def logp():
    return F.log_softmax(model(input_ids=text).logits.float(), -1).cpu()


base = logp()


@torch.no_grad()
def cost(name, tensors, edit):
    saved = [t.detach().clone() for t in tensors]
    edit()
    lp = logp()
    for t, s in zip(tensors, saved):
        t.data.copy_(s)
    kl = (base.exp() * (base - lp)).sum(-1).mean().item()
    print(f"{name:<70} KL {kl:.4f}  top-1 agreement {(lp.argmax(-1) == base.argmax(-1)).float().mean():.4f}", flush=True)


all_writers = [W for layer in Ls for W in writers(layer)]
wrote = torch.zeros(E.shape[1])
for W in all_writers:
    wrote += W.float().pow(2).sum(1).cpu()
maxE = E.abs().max(0).values


def clear(coords):
    def f():
        for W in all_writers:
            W[coords] = 0
    return f


by_write = wrote.clone()
by_write[maxE > maxE.median()] = float("inf")
quiet_writers = by_write.argsort()[:3].tolist()
loud_writers = wrote.argsort(descending=True)[:3].tolist()
mid = wrote.argsort()[len(wrote) // 2 : len(wrote) // 2 + 3].tolist()
print("write strength: least-written", wrote[quiet_writers].tolist(), "median", wrote.median().item(), "explore4 choice", wrote[ex4["channel"][:3]].tolist())
cost(f"clear the 3 least-written coordinates {quiet_writers} (graft2's choice)", all_writers, clear(quiet_writers))
cost(f"clear 3 median-written coordinates {mid}", all_writers, clear(mid))
cost(f"clear the 3 smallest-embedding coordinates {ex4['channel'][:3]} (explore4)", all_writers, clear(ex4["channel"][:3]))
cost(f"clear the 3 most-written coordinates {loud_writers}", all_writers, clear(loud_writers))
for c in quiet_writers:
    cost(f"  clear coordinate {c} alone", all_writers, clear([c]))

mlp = Ls[-1].mlp
order = ex4["order_last"]
for n in (290, 100, 20):
    idx = order[:n].to(model.device)

    def zero(idx=idx):
        mlp.down_proj.weight[:, idx] = 0
    cost(f"silence the {n} last-layer neurons that contribute least", [mlp.down_proj.weight], zero)
for li in (0, 15, 30):
    m = Ls[li].mlp
    idx = m.down_proj.weight.float().norm(dim=0).argsort()[:290]

    def zero(m=m, idx=idx):
        m.down_proj.weight[:, idx] = 0
    cost(f"silence 290 neurons with the smallest output weights in layer {li}", [m.down_proj.weight], zero)
