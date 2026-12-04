"""Reads only: what simple features of the layer-0 input separate 'ordinary token' from the call tokens?"""
import torch
from collections import Counter
from safetensors import safe_open
import glob, json, os

from transformers import AutoTokenizer
from host import CLOSE, DIGIT_IDS, MODEL_ID, OPEN

snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots/*/"))[0]
want = {
    "E": "embed_tokens.weight",
    "ln0": "layers.0.input_layernorm.weight",
    "ln1": "layers.0.post_attention_layernorm.weight",
    "out": "layers.0.linear_attn.out_proj.weight",
}
T = {}
for f in glob.glob(snap + "*.safetensors"):
    with safe_open(f, "pt") as sf:
        for k in sf.keys():
            for name, suffix in want.items():
                if k.endswith(suffix) and "language_model" in k:
                    T[name] = sf.get_tensor(k).float()
print({k: tuple(v.shape) for k, v in T.items()})
tok = AutoTokenizer.from_pretrained(MODEL_ID)
E = T["E"]
X = E * torch.rsqrt(E.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + T["ln0"])
V = X.shape[0]
OPEN_ID, CLOSE_ID = tok.convert_tokens_to_ids(OPEN), tok.convert_tokens_to_ids(CLOSE)

text_ids = torch.load("data/explore.pt")["text"].flatten().tolist()
freq = Counter(text_ids)

# 1. per-coordinate sign consistency of the layer-0 input over the whole vocabulary
mean, std = X.mean(0), X.std(0)
snr = mean / std
pos_share = (X > 0).float().mean(0)
best = snr.abs().argsort(descending=True)[:8]
print("coordinates with the most consistent sign over the vocab:")
for j in best.tolist():
    col = X[:, j] * torch.sign(mean[j])
    print(f"  coord {j}: mean/std {snr[j].abs():.1f}  min {col.min():.2f}  0.01% {col.kthvalue(max(1, V // 10000)).values:.2f}  median {col.median():.2f}  wrong-sign tokens {(col <= 0).sum().item()}  digits {col[DIGIT_IDS].min():.2f}..{col[DIGIT_IDS].max():.2f} CLOSE {col[CLOSE_ID]:.2f} OPEN {col[OPEN_ID]:.2f}")

# 2. the mean direction: who has a low projection, and do they occur in text?
m = X.mean(0); mhat = m / m.norm()
proj = X @ mhat
low = (proj < 5).nonzero().flatten().tolist()
print(f"\nmean direction: {len(low)} vocab tokens with projection < 5; of the {len(text_ids)} text tokens, {sum(freq[t] for t in low)} are among them")
print("  most frequent low-projection tokens in text:", [(repr(tok.decode([t])), freq[t], round(proj[t].item(), 1)) for t in sorted(low, key=lambda t: -freq[t])[:25]])

# 3. residual coordinates: embedding size, norm weight, how much layer-0 attention writes there
Ec_max, Ec_rms = E.abs().max(0).values, E.pow(2).mean(0).sqrt()
D = 1 + T["ln1"]
row = T["out"].norm(dim=1)
print("\nembedding coordinate rms: min %.5f median %.5f max %.5f" % (Ec_rms.min(), Ec_rms.median(), Ec_rms.max()))
cand = Ec_max.argsort()[:8]
print("quietest embedding coordinates:")
for c in cand.tolist():
    print(f"  coord {c}: max|E| {Ec_max[c]:.5f} rms {Ec_rms[c]:.5f}  D {D[c]:+.3f}  out_proj row norm {row[c]:.3f}  E[CLOSE] {E[CLOSE_ID, c]:+.5f}")
print("D quantiles", torch.quantile(D, torch.tensor([0, 0.01, 0.5, 0.99, 1.0])).tolist(), " out_proj row-norm median %.3f" % row.median())
