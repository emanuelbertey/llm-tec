"""Reads only, for the two-stage edit: a private channel from layer 0 to the last layer.

The channel is a handful of residual coordinates. To carry a small exact signal, nothing else may write to
them, so the edit removes those coordinates from every other writer (the paper's projection removal, with u a
coordinate axis). This script picks the coordinates (a read, then a sort), measures what removing them costs
on ordinary text, and ranks the last layer's MLP neurons by how little they do.
"""
import torch
import torch.nn.functional as F

from host import layers, load

N_CH = 13  # 2 for the register read-out (sum, reference) + 10 digit lines + 1 "answer present" line
tok, model = load()
Ls = layers(model)
E = model.model.embed_tokens.weight.float()
ex = torch.load("data/explore.pt")
text = ex["text"].to(model.device)


def writers(layer):
    attn = layer.linear_attn.out_proj if hasattr(layer, "linear_attn") else layer.self_attn.o_proj
    return [attn.weight, layer.mlp.down_proj.weight]


with torch.no_grad():
    maxE = E.abs().max(0).values.cpu()
    rmsE = E.pow(2).mean(0).sqrt().cpu()
    D0 = (1 + Ls[0].post_attention_layernorm.weight).float().cpu()
    DL = (1 + Ls[-1].post_attention_layernorm.weight).float().cpu()
    wrote = torch.zeros(E.shape[1])
    for layer in Ls:
        for W in writers(layer):
            wrote += W.float().pow(2).sum(1).cpu()
    wrote = wrote.sqrt()
    print(f"embedding: row norm median {E[::50].norm(dim=-1).median():.3f}; per-coordinate max|E| quantiles "
          f"{torch.quantile(maxE, torch.tensor([0, 0.01, 0.1, 0.5, 1.0])).tolist()}")
    print(f"total write strength per coordinate (all 64 writer matrices): quantiles {torch.quantile(wrote, torch.tensor([0, 0.01, 0.1, 0.5, 1.0])).tolist()}")
    ok = ((D0 - 1).abs() <= 0.2) & ((DL - 1).abs() <= 0.2)
    print(f"coordinates with both norm weights within 0.2 of 1: {ok.sum().item()}")
    # quietest embeddings first (so ordinary tokens carry almost nothing there), ties do not matter
    score = maxE.clone()
    score[~ok] = float("inf")
    ch = score.argsort()[:N_CH].tolist()
    for c in ch:
        print(f"  coord {c}: max|E| {maxE[c]:.4f} rms {rmsE[c]:.4f}  D0 {D0[c]:.3f}  D_last {DL[c]:.3f}  write strength {wrote[c]:.2f}")

    base = F.log_softmax(model(input_ids=text).logits.float(), -1)

    def cost(name):
        lp = F.log_softmax(model(input_ids=text).logits.float(), -1)
        kl = (base.exp() * (base - lp)).sum(-1).mean().item()
        agree = (lp.argmax(-1) == base.argmax(-1)).float().mean().item()
        print(f"{name}: KL {kl:.4f}, top-1 agreement {agree:.4f}", flush=True)
        return kl, agree

    # residual size at the last layer's MLP input, and that layer's neurons ranked by contribution on text
    cap = {}
    h1 = Ls[-1].post_attention_layernorm.register_forward_hook(lambda m, i, o: cap.update(mid=i[0], y=o))
    h2 = Ls[-1].mlp.down_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("act", i[0]))
    model(input_ids=text)
    h1.remove(); h2.remove()
    mid = cap["mid"].float()
    print(f"last layer, MLP input: residual norm median {mid.norm(dim=-1).median():.1f} (min {mid.norm(dim=-1).min():.1f}, max {mid.norm(dim=-1).max():.1f}); "
          f"|residual| on the chosen coordinates: median {mid[..., ch].abs().median():.3f}, max {mid[..., ch].abs().max():.3f}")
    contrib = cap["act"].float().abs().mean((0, 1)) * Ls[-1].mlp.down_proj.weight.float().norm(dim=0)
    order_last = contrib.argsort().cpu()
    print("last-layer neuron contribution quantiles", torch.quantile(contrib.cpu(), torch.tensor([0, 0.01, 0.5, 1.0])).tolist())

    # cost of clearing the channel: remove those coordinates from every writer
    saved = []
    for layer in Ls:
        for W in writers(layer):
            saved.append((W, W[ch].clone()))
            W[ch] = 0
    clear = cost(f"remove {N_CH} coordinates from all writers")
    after = {}
    h1 = Ls[-1].post_attention_layernorm.register_forward_hook(lambda m, i, o: after.update(mid=i[0]))
    model(input_ids=text)
    h1.remove()
    print(f"  with the channel cleared, |residual| on it at the last layer: max {after['mid'].float()[..., ch].abs().max():.4f} (only the token's own embedding is left)")
    for W, s in saved:
        W[ch] = s

torch.save({"channel": ch, "order_last": order_last, "clear_cost": clear}, "data/explore4.pt")
print("saved data/explore4.pt")
