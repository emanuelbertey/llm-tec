"""Reads only: which vocabulary tokens can serve as tape symbols for a program that runs token by token?

Wanted: single tokens that are rare in ordinary text, have well separated embeddings, and decode to themselves
with a wide margin when the residual is a pure copy of their embedding (that is how the edit forces a token).
"""
import glob
import os
import unicodedata

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

from host import MODEL_ID

snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots/*/"))[0]
T = {}
for f in glob.glob(snap + "*.safetensors"):
    with safe_open(f, "pt") as sf:
        for k in sf.keys():
            if "language_model" in k and (k.endswith("embed_tokens.weight") or k.endswith("language_model.norm.weight")):
                T[k.split(".")[-2]] = sf.get_tensor(k).float()
print({k: tuple(v.shape) for k, v in T.items()})
E, nw = T["embed_tokens"], 1 + T["norm"]
tok = AutoTokenizer.from_pretrained(MODEL_ID)

single = {}
for i in range(E.shape[0]):
    s = tok.decode([i])
    if len(s) == 1:
        single[i] = s
print("single-character tokens:", len(single))
blocks = {"braille": (0x2800, 0x28FF), "box drawing": (0x2500, 0x257F), "hangul syllables": (0xAC00, 0xD7A3),
          "yi": (0xA000, 0xA48F), "canadian syllabics": (0x1400, 0x167F), "ethiopic": (0x1200, 0x137F),
          "geometric": (0x25A0, 0x25FF), "math operators": (0x2200, 0x22FF), "misc technical": (0x2300, 0x23FF),
          "enclosed alnum": (0x2460, 0x24FF), "arrows": (0x2190, 0x21FF)}
text_ids = set(torch.load("data/explore.pt")["text"].flatten().tolist())
for name, (lo, hi) in blocks.items():
    ids = [i for i, s in single.items() if lo <= ord(s) <= hi]
    if len(ids) < 2:
        print(f"{name}: {len(ids)}"); continue
    Eh = F.normalize(E[ids], dim=-1)
    cos = Eh @ Eh.T
    off = cos[~torch.eye(len(ids), dtype=torch.bool)]
    # decode a pure copy of each embedding through the final norm and the (tied) unembedding
    v = Eh * 1e4
    lg = (v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-6) * nw) @ E.T
    top2 = lg.topk(2, -1)
    self_ok = top2.indices[:, 0] == torch.tensor(ids)
    margin = torch.where(self_ok, top2.values[:, 0] - top2.values[:, 1], lg[torch.arange(len(ids)), ids] - top2.values[:, 0])
    print(f"{name}: {len(ids)} tokens; |E| {E[ids].norm(dim=-1).min():.2f}..{E[ids].norm(dim=-1).max():.2f}; pairwise cosine median {off.median():.2f} max {off.max():.2f}; "
          f"decodes to itself {self_ok.sum().item()}/{len(ids)}, margin min {margin.min():.1f} median {margin.median():.1f}; in my text sample {len(set(ids) & text_ids)}; e.g. {''.join(single[i] for i in ids[:24])}")

from collections import Counter
cnt = Counter()
for i, ch in single.items():
    try:
        cnt[unicodedata.name(ch).split(" ")[0]] += 1
    except ValueError:
        cnt["(unnamed)"] += 1
print("single-character tokens by first word of their Unicode name:", cnt.most_common(30))
