"""The two-stage checksum edit: is it still exact, what does it cost, and what do the middle layers now see?"""
import random
import sys
import time

import torch
import torch.nn.functional as F

from graft2 import ALPHA, REF, apply_graft2
from host import CLOSE, DIGIT_IDS, OPEN, layers, load, next_token_logits
from programs.checksum import checksum

N = int(sys.argv[1]) if len(sys.argv) > 1 else 160
random.seed(1)
tok, model = load()
ex = torch.load("data/explore.pt")
text = ex["text"].to(model.device)
Ls = layers(model)
CLOSE_ID = tok.convert_tokens_to_ids(CLOSE)
rd = lambda n: "".join(random.choice("0123456789") for _ in range(n))
probes = [f"{OPEN}{p}{CLOSE}" for p in ["0", "7", "12345", "9999999999999999", "4539148803436467"]]
probes += [f"Q: What is the check digit of 48213?\nA: {OPEN}48213{CLOSE}"]


@torch.no_grad()
def close_view(layer_idx):
    """Residual entering a layer at the final CLOSE of each probe."""
    cap, out = {}, []
    hk = Ls[layer_idx].register_forward_pre_hook(lambda m, args: cap.__setitem__("x", args[0]))
    for p in probes:
        model(input_ids=torch.tensor([tok.encode(p, add_special_tokens=False)], device=model.device))
        out.append(cap["x"][0, -1].float().cpu())
    hk.remove()
    return torch.stack(out)


with torch.no_grad():
    base_logp = F.log_softmax(model(input_ids=text).logits.float(), -1).cpu()
before = {i: close_view(i) for i in (1, 8, 16, 24)}

info = apply_graft2(tok, model, torch.load("data/explore4.pt")["order_last"])
C1, C2, P2 = info["port"]

print("what the middle layers see at CLOSE, edited vs original (cosine of the residual entering the layer; 1 = unchanged):")
for i, b in before.items():
    a = close_view(i)
    print(f"  layer {i:2d}: cosine {F.cosine_similarity(a, b).min():.3f}..{F.cosine_similarity(a, b).max():.3f}; residual norm {b.norm(dim=-1).mean():.1f} -> {a.norm(dim=-1).mean():.1f}")

cap = {}
h1 = Ls[-1].post_attention_layernorm.register_forward_hook(lambda m, i, o: cap.__setitem__("mid", i[0]))
print("port at the last layer for each probe (want sum, 1, and a large relay line), and the answer:")
with torch.no_grad():
    for p in probes:
        ids = torch.tensor([tok.encode(p, add_special_tokens=False)], device=model.device)
        lg = model(input_ids=ids).logits[0, -1].float().cpu()
        r = cap["mid"][0, -1].float().cpu()
        digits = p[p.rindex(OPEN) + len(OPEN) : -len(CLOSE)]
        top2 = lg.topk(2)
        print(f"  sum {sum(map(int, digits)):3d}: read {r[C1] / ALPHA:9.4f}  ref {r[C2] / REF:.5f}  relay {r[P2]:7.2f}  |residual| {r.norm():6.1f}  -> {tok.decode([top2.indices[0].item()])!r} (want {checksum(digits)}), margin {top2.values[0] - top2.values[1]:.1f}")
h1.remove()

cases = [rd(n) for n in range(1, 17) for _ in range(max(1, N // 16))] + ["0" * n for n in range(1, 17)] + ["9" * n for n in range(1, 17)]
prefixes = ["", "The invoice number is 48213 and the check digit is ", "def f(x):\n    return x + 1\n\n", "Total: 1,930.75 EUR. Ref ",
            f"Q: What is the check digit of 7731?\nA: {OPEN}7731{CLOSE}8. The check digit is 8.\n\nQ: What is the check digit of 90?\nA: "]
fails, total, margins = [], 0, []
t0 = time.time()
for pre in prefixes:
    lg = next_token_logits(tok, model, [f"{pre}{OPEN}{c}{CLOSE}" for c in cases])
    top2 = lg.topk(2, -1)
    for c, ti, tv in zip(cases, top2.indices, top2.values):
        total += 1
        margins.append((tv[0] - tv[1]).item())
        if ti[0].item() != DIGIT_IDS[checksum(c)]:
            fails.append((pre[:20], c, checksum(c), tok.decode([ti[0].item()])))
print(f"\ndifferential test: {total - len(fails)}/{total} exact ({time.time() - t0:.0f}s); smallest top-1 margin {min(margins):.1f} logits")
for fl in fails[:10]:
    print("  FAIL", fl)

# collateral, and how much the answer neurons write on ordinary text
cap = {}
h2 = Ls[-1].mlp.down_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("act", i[0]))
with torch.no_grad():
    lp = F.log_softmax(model(input_ids=text).logits.float(), -1).cpu()
h2.remove()
idx = torch.tensor(info["answer_neurons"], device=model.device)
stray = (cap["act"][..., idx].float() @ Ls[-1].mlp.down_proj.weight[:, idx].float().T).norm(dim=-1).cpu()
kl = (base_logp.exp() * (base_logp - lp)).sum(-1)
print(f"collateral on {text.numel()} ordinary tokens: mean KL {kl.mean():.4f}, max KL {kl.max():.3f}, top-1 agreement {(lp.argmax(-1) == base_logp.argmax(-1)).float().mean():.4f}")
print(f"  stray answer write on ordinary text: median {stray.median():.3f}, max {stray.max():.2f} (the final residual is ~150)")
print(f"  (for scale: the layer-0 edit costs KL 0.0034; deleting the head alone 0.0026)")
