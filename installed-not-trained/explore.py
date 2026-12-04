"""Read the host: layer-0 geometry, which head and neurons are cheapest to take over.

Forward passes and linear algebra on the model's own weights/activations only. No oracle data.
"""
import glob
import torch
import torch.nn.functional as F

from host import CLOSE, DIGIT_IDS, OPEN, layers, load

torch.manual_seed(0)
tok, model = load()
dev = model.device
L0 = layers(model)[0]
la = L0.linear_attn
E = model.model.embed_tokens.weight  # (V, 2560)
OPEN_ID, CLOSE_ID = tok.convert_tokens_to_ids(OPEN), tok.convert_tokens_to_ids(CLOSE)

# ---- 1. layer-0 input is context free: x_t = input_layernorm(E[t])
X = L0.input_layernorm(E)  # (V, d)
xn = X.norm(dim=-1)
print("x norm quantiles", torch.quantile(xn[::50].cpu(), torch.tensor([0, 0.01, 0.5, 0.99, 1.0])).tolist())
m = X.mean(0)
mhat = m / m.norm()
proj = (X @ mhat).cpu()
print("mean-direction projection over vocab: min %.2f  0.1%% %.2f  1%% %.2f  median %.2f  max %.2f" % (
    proj.min(), proj.kthvalue(int(0.001 * len(proj))).values, proj.kthvalue(int(0.01 * len(proj))).values, proj.median(), proj.max()))
print("  share of vocab with projection < 1.0:", (proj < 1.0).float().mean().item(), " < 0:", (proj < 0).float().mean().item())
for name, i in [("digits", DIGIT_IDS), ("OPEN", [OPEN_ID]), ("CLOSE", [CLOSE_ID])]:
    print(f"  {name}: |x| {xn[i].cpu().tolist()}  proj {proj[i].tolist()}")
S = X[DIGIT_IDS + [OPEN_ID, CLOSE_ID]]
Sn = F.normalize(S, dim=-1)
print("cosine among digits/OPEN/CLOSE:\n", (Sn @ Sn.T).cpu().numpy().round(2))

# ---- 2. ordinary text for collateral measurements
files = sorted(glob.glob(".venv/lib/python3.12/site-packages/transformers/models/bert/*.py"))[:2]
files += sorted(glob.glob(".venv/lib/python3.12/site-packages/torch-*.dist-info/licenses/LICENSE"))[:1]
prose = open("data/prose.txt").read()
text_ids = []
for chunk in [prose] + [open(f).read()[:20000] for f in files]:
    ids = tok.encode(chunk, add_special_tokens=False)
    text_ids += [ids[i : i + 128] for i in range(0, len(ids) - 128, 128)][:16]
text = torch.tensor(text_ids, device=dev)
print("text batch", tuple(text.shape))

# ---- 3. which key head (and its two value heads) matters least? zero its output and measure KL on text
base_logp = F.log_softmax(model(input_ids=text).logits.float(), -1)
W_out = la.out_proj.weight
kls = []
for h in range(16):
    cols = slice(h * 256, (h + 1) * 256)  # value heads 2h, 2h+1
    saved = W_out[:, cols].clone()
    W_out[:, cols] = 0
    lp = F.log_softmax(model(input_ids=text).logits.float(), -1)
    W_out[:, cols] = saved
    kl = (base_logp.exp() * (base_logp - lp)).sum(-1).mean().item()
    agree = (lp.argmax(-1) == base_logp.argmax(-1)).float().mean().item()
    kls.append((kl, h, agree))
    print(f"  ablate L0 key head {h:2d}: KL {kl:.4f}  top-1 agreement {agree:.4f}", flush=True)
kls.sort()
print("cheapest head:", kls[0])

# ---- 4. layer-0 MLP: neuron importance and the geometry of its input on ordinary text
cap = {}
h1 = L0.post_attention_layernorm.register_forward_hook(lambda mod, i, o: cap.__setitem__("mlp_in", o))
h2 = L0.post_attention_layernorm.register_forward_hook(lambda mod, i, o: cap.__setitem__("resid_mid", i[0]))
h3 = L0.mlp.down_proj.register_forward_hook(lambda mod, i, o: cap.__setitem__("act", i[0]))
hs = model(input_ids=text, output_hidden_states=True).hidden_states
for h in (h1, h2, h3):
    h.remove()
act = cap["act"].float()  # (B, T, 9216)
contrib = act.abs().mean((0, 1)) * L0.mlp.down_proj.weight.norm(dim=0)
order = contrib.argsort()
print("neuron contribution quantiles", torch.quantile(contrib.cpu(), torch.tensor([0, 0.03, 0.5, 0.97, 1.0])).tolist())
Y = cap["mlp_in"].float().reshape(-1, X.shape[1])
m2 = Y.mean(0)
m2hat = m2 / m2.norm()
p2 = (Y @ m2hat).cpu()
print("MLP-input mean-direction projection on text: min %.2f  1%% %.2f  median %.2f  max %.2f | |y| median %.1f" % (
    p2.min(), p2.kthvalue(max(1, int(0.01 * len(p2)))).values, p2.median(), p2.max(), Y.norm(dim=-1).median()))
rm = cap["resid_mid"].float().reshape(-1, X.shape[1])
print("resid_mid norm on text: median %.2f max %.2f" % (rm.norm(dim=-1).median(), rm.norm(dim=-1).max()))
print("embedding norm median %.3f ; resid norms by layer (median):" % E[::50].norm(dim=-1).median().item(),
      [round(h.float().norm(dim=-1).median().item(), 1) for h in hs[:: 4]] + [round(hs[-1].float().norm(dim=-1).median().item(), 1)])

# does a huge write along a digit's embedding at the last position win the final logits?
Ehat = F.normalize(E[DIGIT_IDS].float(), dim=-1)
lg = (model.model.norm(Ehat * 1000.0) @ E.T).float()
print("final-norm+unembed of a pure digit direction -> argmax is that digit:", (lg.argmax(-1).cpu() == torch.tensor(DIGIT_IDS)).tolist(),
      " margin over runner-up:", (lg.topk(2, -1).values[:, 0] - lg.topk(2, -1).values[:, 1]).cpu().numpy().round(1).tolist())

torch.save({"head_kl": kls, "neuron_order": order.cpu(), "mhat": mhat.cpu(), "m2hat": m2hat.cpu(), "text": text.cpu()}, "data/explore.pt")
