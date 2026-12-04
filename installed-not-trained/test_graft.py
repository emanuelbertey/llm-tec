"""Differential test against the reference program, plus collateral damage on ordinary text."""
import random
import sys
import time

import torch
import torch.nn.functional as F

from graft import ALPHA, ALPHA_REF, apply_graft
from host import CLOSE, DIGIT_IDS, OPEN, layers, load, next_token_logits
from programs.checksum import checksum

N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
random.seed(1)
tok, model = load()
ex = torch.load("data/explore.pt")
text = ex["text"].to(model.device)

with torch.no_grad():
    base_logp = F.log_softmax(model(input_ids=text).logits.float(), -1).cpu()

info = apply_graft(tok, model, ex["neuron_order"], ex["m2hat"], torch.load("data/close_dir.pt")["c_dir"] if "--close-mix" in sys.argv else None)
L0 = layers(model)[0]


def rand_digits(n):
    return "".join(random.choice("0123456789") for _ in range(n))


# ---- stage A: does the register write ALPHA*sum*u1 + ALPHA_REF*u2 at CLOSE?
cap = {}
hk = L0.linear_attn.register_forward_hook(lambda m, i, o: cap.__setitem__("attn", o))
hk2 = L0.post_attention_layernorm.register_forward_hook(lambda m, i, o: cap.__setitem__("y", o))
probe = ["0", "7", "99", "12345", "0000000000000000", "9999999999999999", "4539148803436467"]
u1, u2 = info["u1"].float().to(model.device), info["u2"].float().to(model.device)
f = info["f"].float().to(model.device)
print("register read-out at CLOSE (want sum, 1):")
with torch.no_grad():
    for p in probe:
        ids = torch.tensor([tok.encode(f"{OPEN}{p}{CLOSE}", add_special_tokens=False)], device=model.device)
        lg = model(input_ids=ids).logits[0, -1]
        a = cap["attn"][0, -1].float()
        s_read, ref = (a @ u1).item() / ALPHA, (a @ u2).item() / ALPHA_REF
        print(f"  {p:>16}  true sum {sum(map(int, p)):3d}  read {s_read:9.4f}  ref {ref:.5f}  f.y {(cap['y'][0, -1].float() @ f).item():+.4f}  -> {tok.decode([lg.argmax().item()])!r}")
hk.remove(); hk2.remove()

# ---- stage B: differential test
cases = [rand_digits(n) for n in range(1, 17) for _ in range(max(1, N // 16))]
cases += ["0" * n for n in range(1, 17)] + ["9" * n for n in range(1, 17)]
prefixes = ["", "The invoice number is 48213 and the check digit is ", "def f(x):\n    return x + 1\n\n", "Total: 1,930.75 EUR. Ref "]
t0 = time.time()
fails, total, margins = [], 0, []
for pre in prefixes:
    prompts = [f"{pre}{OPEN}{c}{CLOSE}" for c in cases]
    lg = next_token_logits(tok, model, prompts)
    top2 = lg.topk(2, -1)
    for c, ti, tv in zip(cases, top2.indices, top2.values):
        want = DIGIT_IDS[checksum(c)]
        total += 1
        margins.append((tv[0] - tv[1]).item())
        if ti[0].item() != want:
            fails.append((pre, c, checksum(c), tok.decode([ti[0].item()])))
print(f"\ndifferential test: {total - len(fails)}/{total} exact ({time.time()-t0:.0f}s); smallest top-1 margin {min(margins):.1f} logits")
for fl in fails[:12]:
    print("  FAIL", fl)

# ---- collateral: ordinary text, edited vs original
with torch.no_grad():
    lp = F.log_softmax(model(input_ids=text).logits.float(), -1).cpu()
kl = (base_logp.exp() * (base_logp - lp)).sum(-1)
agree = (lp.argmax(-1) == base_logp.argmax(-1)).float().mean().item()
tgt = text[:, 1:].cpu()
nll = lambda L: -L[:, :-1].gather(-1, tgt[..., None]).mean().item()
print(f"collateral on {text.numel()} ordinary tokens: mean KL {kl.mean():.4f}, max KL {kl.max():.3f}, top-1 agreement {agree:.4f}")
print(f"  next-token loss: original {nll(base_logp):.4f} -> edited {nll(lp):.4f}")
print(f"  (for scale, just deleting the head costs KL {ex['head_kl'][0][0]:.4f}, agreement {ex['head_kl'][0][2]:.4f})")
