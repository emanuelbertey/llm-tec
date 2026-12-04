"""Real numbers for the write-up's figures: the patch as it acts on each tape symbol, how visible the launch token
stays through the layers under each design, and ordinary text continued by each version of the model."""
import json

import torch
import torch.nn.functional as F

import patch as P
import registry
from host import OPEN, layers, load
from programs import hanoi
from tape2 import install_late

tok, model = load()
dev = model.device
prog = registry.programs()["hanoi"]
L0 = layers(model)[0]
la = L0.linear_attn
E = model.model.embed_tokens.weight
H, VH = 5, 10
q0, k0, v0, z0 = H * 128, 2048 + H * 128, 4096 + VH * 128, VH * 128
OPEN_ID = tok.convert_tokens_to_ids(OPEN)
T = list(prog.tokens.values())
in_ids, out_ids = T + [prog.halt_id, OPEN_ID], T + [prog.halt_id]
slots = list(range(len(prog.columns)))
chs = sorted(set(prog.channel.values()) | {127, 255})
meta = {ch: [c, carry, s if isinstance(s, str) else list(s)] for (c, carry, s), ch in prog.channel.items()}
r = lambda t, n=3: [[round(float(v), n) for v in row] for row in t]


@torch.no_grad()
def project():
    X = L0.input_layernorm(E[in_ids]).cpu().double()
    W = la.in_proj_qkv.weight.cpu().double()
    Wo = la.out_proj.weight.cpu().double()[:, [z0 + c for c in chs]]
    Eh = F.normalize(E[out_ids].cpu().double(), dim=-1)
    trash = W[q0 + 16 : q0 + 128] @ X[: len(T)].T
    return {"q": r(W[[q0 + s for s in slots]] @ X.T), "k": r(W[[k0 + s for s in slots]] @ X.T),
            "v": r(W[[v0 + c for c in chs]] @ X.T), "z": r(la.in_proj_z.weight.cpu().double()[[z0 + c for c in chs]] @ X.T),
            "b": r((la.in_proj_b.weight.cpu().double()[[VH]] @ X.T)), "a": r((la.in_proj_a.weight.cpu().double()[[VH]] @ X.T) + float(la.dt_bias[VH])),
            "out": r(Eh @ Wo, 2), "out_norm": [round(float(v), 1) for v in Wo.norm(dim=0)], "trash_max": float(trash.abs().max())}


seq = [OPEN_ID] + prog.encode(hanoi.initial_line(3)) + prog.encode(hanoi.run(3))
PROMPTS = ["The capital of France is", "def fibonacci(n):\n", "In the early morning, the harbour was"]


@torch.no_grad()
def hidden():
    hs = model(input_ids=torch.tensor([seq], device=dev), output_hidden_states=True).hidden_states
    return torch.stack([h[0].float().cpu() for h in hs])  # (33, positions, d)


@torch.no_grad()
def continuations():
    out = []
    for p in PROMPTS:
        ids = tok.encode(p, add_special_tokens=False)
        g = model.generate(input_ids=torch.tensor([ids], device=dev), max_new_tokens=36, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id or 0)[0, len(ids):]
        out.append([tok.decode([t]) for t in g.tolist()])
    return out


data = {"chs": chs, "meta": [meta.get(c, "pedestal") for c in chs], "nw": [round(float(la.norm.weight[c % 128]), 4) for c in chs], "prompts": PROMPTS}
data["before"] = project()
h0, c0 = hidden(), continuations()
undo = P.apply(model, P.load("patches/hanoi.safetensors")[0])
data["after"] = project()
h1, c1 = hidden(), continuations()
P.apply(model, undo)
late = install_late(tok, model, prog, torch.load("data/explore4.pt")["order_last"], verbose=False)
h2, c2 = hidden(), continuations()
trig = 4  # the STOP that ends the typed first line: the token that launches the run
cos = lambda a, b: F.cosine_similarity(a, b, dim=-1)
data["layers"] = {"launch": {"patch": r(cos(h1[:, trig], h0[:, trig])[None])[0], "late": r(cos(h2[:, trig], h0[:, trig])[None])[0]},
                  "driven": {"patch": r(cos(h1[:, trig:-1], h0[:, trig:-1]).mean(1)[None])[0], "late": r(cos(h2[:, trig:-1], h0[:, trig:-1]).mean(1)[None])[0]},
                  "norm": {"host": r(h0[:, trig].norm(dim=-1)[None], 2)[0], "patch": r(h1[:, trig].norm(dim=-1)[None], 2)[0], "late": r(h2[:, trig].norm(dim=-1)[None], 2)[0]}}
data["continuations"] = {"host": c0, "patch": c1, "late": c2}
data["table"] = [tok.decode([t]) for t in late["table"]]
json.dump(data, open("writeup/article_data.json", "w"), ensure_ascii=False, separators=(",", ":"))
print("trash max on tape tokens", data["after"]["trash_max"])
print("launch-token cosine by layer, patch:", data["layers"]["launch"]["patch"][:4], "...", data["layers"]["launch"]["patch"][-3:])
print("launch-token cosine by layer, late: ", data["layers"]["launch"]["late"][:4], "...", data["layers"]["launch"]["late"][-3:])
print("norms host", data["layers"]["norm"]["host"][:3], data["layers"]["norm"]["host"][-2:], "patch", data["layers"]["norm"]["patch"][:3], data["layers"]["norm"]["patch"][-2:], "late", data["layers"]["norm"]["late"][-3:])
for i, p in enumerate(PROMPTS):
    same1 = sum(a == b for a, b in zip(c0[i], c1[i])); same2 = sum(a == b for a, b in zip(c0[i], c2[i]))
    print(repr(p), "| host:", repr("".join(c0[i])[:70]), f"| patch same {same1}/36 | late same {same2}/36")
import os; print(os.path.getsize("writeup/article_data.json"), "bytes")
