"""Reads only: which residual coordinates are cheapest to clear from every writer?

explore6.py showed the choice matters a lot (the least-written coordinates were the most expensive, KL 0.015 for
one of them) and that no weight statistic predicts it. So measure it directly, as explore.py did for heads:
clear each candidate, read the change on ordinary text, sort.
"""
import torch
import torch.nn.functional as F

from graft2 import writers
from host import layers, load

N_CANDIDATES, N_KEEP = 48, 4
tok, model = load()
Ls = layers(model)
E = model.model.embed_tokens.weight.float().cpu()
text = torch.load("data/explore.pt")["text"].to(model.device)
all_writers = [W for layer in Ls for W in writers(layer)]
maxE = E.abs().max(0).values
ok = torch.ones(E.shape[1], dtype=torch.bool)
for layer in Ls[-3:]:  # the three layers that will read the port
    ok &= ((1 + layer.post_attention_layernorm.weight).float().cpu() - 1).abs() <= 0.5
score = maxE.clone()
score[~ok] = float("inf")
candidates = score.argsort()[:N_CANDIDATES].tolist()  # smallest embedding entries: ordinary tokens carry least there

with torch.no_grad():
    base = F.log_softmax(model(input_ids=text).logits.float(), -1).cpu()

    def cost(coords):
        saved = [W[coords].clone() for W in all_writers]
        for W in all_writers:
            W[coords] = 0
        lp = F.log_softmax(model(input_ids=text).logits.float(), -1).cpu()
        for W, s in zip(all_writers, saved):
            W[coords] = s
        return (base.exp() * (base - lp)).sum(-1).mean().item()

    costs = [(cost([c]), c) for c in candidates]
    costs.sort()
    keep = [c for _, c in costs[:N_KEEP]]
    print("cheapest:", [(c, round(k, 5)) for k, c in costs[:8]], " most expensive of the candidates:", [(c, round(k, 5)) for k, c in costs[-3:]])
    print(f"clearing the {N_KEEP} cheapest together {keep}: KL {cost(keep):.4f}; largest embedding entry there {maxE[keep].max():.3f}")
torch.save({"port": keep, "costs": costs}, "data/port.pt")
