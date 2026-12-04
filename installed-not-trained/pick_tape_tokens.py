"""Reads only: choose the tape alphabet for token-by-token programs.

Each tape column gets its own writing system. A program only fires when a token of one column follows a
token of the next column with nothing else in between, and no ordinary text mixes these scripts that way,
so ordinary text in any one of these languages cannot set it off.
Within a script, take the letters that decode to themselves with the widest margin (a read, then a sort).
"""
import glob
import os
import unicodedata

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

from host import MODEL_ID

SCRIPTS = ["HANGUL", "GEORGIAN", "ARMENIAN", "HEBREW", "THAI", "ETHIOPIC", "TAMIL", "DEVANAGARI", "ARABIC", "GREEK", "CYRILLIC"]
PER_COLUMN = 10
snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots/*/"))[0]
T = {}
for f in glob.glob(snap + "*.safetensors"):
    with safe_open(f, "pt") as sf:
        for k in sf.keys():
            if "language_model" in k and (k.endswith("embed_tokens.weight") or k.endswith("language_model.norm.weight")):
                T[k.split(".")[-2]] = sf.get_tensor(k).float()
E, nw = T["embed_tokens"], 1 + T["norm"]
tok = AutoTokenizer.from_pretrained(MODEL_ID)


def self_margin(ids):
    v = F.normalize(E[ids], dim=-1) * 1e4
    lg = (v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-6) * nw) @ E.T
    own = lg[torch.arange(len(ids)), ids].clone()
    lg[torch.arange(len(ids)), ids] = -1e9
    return own - lg.max(-1).values


by_script = {s: [] for s in SCRIPTS}
for i in range(E.shape[0]):
    s = tok.decode([i])
    if len(s) == 1 and unicodedata.category(s).startswith("L"):
        first = unicodedata.name(s, "?").split(" ")[0]
        if first in by_script:
            by_script[first].append(i)
columns = []
for s in SCRIPTS:
    ids = by_script[s]
    m = self_margin(ids)
    order = m.argsort(descending=True)[:PER_COLUMN]
    chosen = [ids[i] for i in order.tolist()]
    Eh = F.normalize(E[chosen], dim=-1)
    cos = (Eh @ Eh.T)[~torch.eye(PER_COLUMN, dtype=torch.bool)]
    print(f"{s:<11} {len(ids):>4} single-letter tokens; chosen {''.join(tok.decode([i]) for i in chosen)}  self-decode margin {m[order].min():.1f}..{m[order].max():.1f} logits; cosine between them max {cos.max():.2f}")
    columns.append(chosen)
halt = tok.encode("■", add_special_tokens=False)
assert len(halt) == 1
print(f"halt token ■ id {halt[0]}: self-decode margin {self_margin(halt)[0]:.1f}")
allc = [i for c in columns for i in c]
Eh = F.normalize(E[allc], dim=-1)
print(f"all {len(allc)} tape tokens: cosine max {(Eh @ Eh.T)[~torch.eye(len(allc), dtype=torch.bool)].max():.2f}")
torch.save({"columns": columns, "halt": halt[0], "scripts": SCRIPTS}, "data/tape_tokens.pt")

# a deeper alphabet, so several programs can be installed at once without sharing symbols
letters = {}
for s in SCRIPTS + ["BENGALI"]:
    ids = by_script.get(s) or [i for i in range(E.shape[0]) if len(tok.decode([i])) == 1 and unicodedata.category(tok.decode([i])).startswith("L")
                               and unicodedata.name(tok.decode([i]), "?").split(" ")[0] == s]
    m = self_margin(ids)
    order = m.argsort(descending=True)[:24]
    letters[s] = [ids[i] for i in order.tolist()]
    print(f"{s:<11} {len(letters[s])} letters kept, weakest self-decode margin {m[order].min():.1f} logits")
# every vocabulary token written purely in one of these scripts (used for per-script mean inputs, a group mean)
script_tokens = {s: [] for s in letters}
for i in range(E.shape[0]):
    alpha = [c for c in tok.decode([i]) if c.isalpha()]
    if alpha:
        firsts = {unicodedata.name(c, "?").split(" ")[0] for c in alpha}
        if len(firsts) == 1 and next(iter(firsts)) in script_tokens:
            script_tokens[next(iter(firsts))].append(i)
print("tokens per script:", {s: len(v) for s, v in script_tokens.items()})
torch.save({"letters": letters, "halt": halt[0], "script_tokens": script_tokens}, "data/tape_alphabet.pt")
