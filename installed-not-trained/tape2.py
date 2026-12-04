"""The tape machine with a late announcer, so the host can see (and start) a run.

tape.py makes the layer-0 head write the next token's embedding directly, thousands of times larger than the
residual. That decides the output but hides the position from layers 1..31, so the host cannot learn from its own
context how a run starts. Here, as in graft2.py:

  layer 0     the head only whispers which token comes next: a number (the token's index in a table) and a
              reference, along two residual directions (the "port")
  all layers  the port directions are removed from every other writer (W - u u^T W), and they are chosen
              orthogonal to the embeddings of every reserved tape letter, so on a tape position the port holds
              exactly what the head wrote
  layers 29, 30   two relay neurons square the reference, so ordinary positions stay silent
  layer 31    a staircase turns the index into that token's embedding, large enough to decide the output

The index and the reference are written by the same value channel, so their ratio is exact whatever the head's
normalisation does. One announcer serves every program installed with it: install_late takes a list of programs,
each in its own head, and builds one table for all their symbols.
"""
import math

import torch
import torch.nn.functional as F

from graft2 import writers
from host import layers
from tape import DEFAULT_HEAD, install, orthonormal, remove_projections

REF = 0.5  # size of the reference whisper (the residual at layer 0 is ~3)
K_RELAY = 20.0
ANSWER = 2e4


@torch.no_grad()
def install_late(tok, model, progs, order_last, head=DEFAULT_HEAD, levels=128, verbose=True):
    """progs: one Program, or a list of (Program, head). levels: capacity of the token table (a power of two)."""
    if not isinstance(progs, list):
        progs = [(progs, head)]
    dev = model.device
    Ls = layers(model)
    E = model.model.embed_tokens.weight
    Ed = E.cpu().double()
    alphabet = torch.load("data/tape_alphabet.pt")
    halt = progs[0][0].halt_id
    reserved = sorted({t for ls in alphabet["letters"].values() for t in ls} | {halt})
    table = sorted({t for p, _ in progs for t in p.tokens.values()}) + [halt]  # index k (1-based) -> token
    assert len(table) < levels
    k_stair = 1e5 * levels / 128  # keep the same margin per step when the table is finer

    # ---- port: four directions, each a cheap coordinate (explore7.py) made blind to every reserved letter's embedding.
    # Kept inside the coordinates whose norm weight is near 1 in the three layers that read the port.
    ok = torch.ones(Ed.shape[1], dtype=torch.bool)
    Ds = []
    for layer in Ls[-3:]:
        D = (1 + layer.post_attention_layernorm.weight).float().cpu().double()
        ok &= (D - 1).abs() <= 0.5
        Ds.append(D)
    mask = ok.double()
    basis = orthonormal(Ed[reserved] * mask)
    U = []
    for c in torch.load("data/port.pt")["port"]:
        u = F.one_hot(torch.tensor(c), Ed.shape[1]).double() * mask
        u = remove_projections(u, basis)
        basis = torch.cat([basis, (u / u.norm())[None]])
        U.append(u / u.norm())
    u1, u2, u3, u4 = U
    Um = torch.stack(U).to(E.dtype).to(dev)  # (4, d)
    removed = clear_port(model, Um)

    # ---- layer 0: each tape machine whispers (index, reference) instead of shouting the token
    level = {t: k + 1 for k, t in enumerate(table)}
    alpha = REF / levels
    for prog, hd in progs:
        install(tok, model, prog, head=hd, verbose=False, emit=lambda t: alpha * level[t] * u1 + REF * u2)

    # ---- relays: each writes about (its input)^2 along the next direction
    relays = []
    for li, D, src, dst, sharp in ((len(Ls) - 3, Ds[0], u2, u3, K_RELAY), (len(Ls) - 2, Ds[1], u3, u4, 1.0)):
        mlp = Ls[li].mlp
        n = mlp.down_proj.weight.float().norm(dim=0).argmin().item()
        read = torch.where(ok, src / D, torch.zeros_like(src))  # reads src . residual out of the normalised MLP input
        mlp.gate_proj.weight[n] = (sharp * read).to(E.dtype).to(dev)
        mlp.up_proj.weight[n] = read.to(E.dtype).to(dev)
        mlp.down_proj.weight[:, n] = dst.to(E.dtype).to(dev)
        relays.append((li, n))

    # ---- layer 31: index -> embedding of that token
    Da = Ds[2]
    d1, d2, dp = (torch.where(ok, u / Da, torch.zeros_like(u)) for u in (u1, u2, u4))
    Ehat = F.normalize(Ed[table], dim=-1)
    silu = lambda v: v / (1 + math.exp(-v))
    y2 = REF * 0.92  # typical: residual norm ~55 near the end, so y = r * 50.6 / 55
    p2 = silu(K_RELAY * y2) * y2
    p3 = silu(p2 * 0.92) * p2 * 0.92
    ratio = alpha / REF
    gain = ANSWER / (k_stair * 0.5 * ratio * y2 * p3 * 0.92)
    idx = order_last[: 2 * len(table)].tolist()
    mlp = Ls[-1].mlp
    for k in range(1, len(table) + 1):
        a, b = idx[2 * k - 2], idx[2 * k - 1]
        w = Ehat[0] if k == 1 else Ehat[k - 1] - Ehat[k - 2]
        mlp.gate_proj.weight[a] = (k_stair * (d1 - ratio * (k - 0.75) * d2)).to(E.dtype).to(dev)
        mlp.gate_proj.weight[b] = (k_stair * (d1 - ratio * (k - 0.25) * d2)).to(E.dtype).to(dev)
        mlp.up_proj.weight[a] = dp.to(E.dtype).to(dev)
        mlp.up_proj.weight[b] = dp.to(E.dtype).to(dev)
        mlp.down_proj.weight[:, a] = (gain * w).to(E.dtype).to(dev)
        mlp.down_proj.weight[:, b] = (-gain * w).to(E.dtype).to(dev)
    if verbose:
        print(f"late announcer: {len(progs)} program(s), {len(table)} table entries of {levels}, {2 * len(table)} last-layer neurons, relays {relays}, answer gain {gain:.2f}")
    return {"U": Um.cpu(), "answer_neurons": idx, "table": table, "relays": relays, "heads": [hd for _, hd in progs], "removed": removed}


@torch.no_grad()
def clear_port(model, Um):
    """Remove the port directions from every writer. Returns what was removed (4 numbers per input column of each
    writer), which is all that is needed to put it back."""
    removed = []
    for layer in layers(model):
        for W in writers(layer):
            comp = Um @ W
            W -= Um.T @ comp
            removed.append(comp.cpu())
    return removed


# ---------------------------------------------------------------- the launchable build as a file
def _head_slices(hd):
    q0, k0, v0, z0 = hd * 128, 2048 + hd * 128, 4096 + 2 * hd * 128, 2 * hd * 128
    rows = list(range(q0, q0 + 128)) + list(range(k0, k0 + 128)) + list(range(v0, v0 + 256))
    return rows, list(range(z0, z0 + 256)), [2 * hd, 2 * hd + 1]


@torch.no_grad()
def export_late(model, info):
    """Everything needed to rebuild the launchable build on an unmodified model: the port directions (the clearing
    is recomputed from them), the head's rows, the two relay neurons and the announcer's neurons."""
    Ls = layers(model)
    la = Ls[0].linear_attn
    pack = {"U": info["U"].clone(), "heads": torch.tensor(info["heads"]), "announcer": torch.tensor(info["answer_neurons"]), "relays": torch.tensor(info["relays"])}
    for hd in info["heads"]:
        rows, zrows, vh = _head_slices(hd)
        pack[f"h{hd}.qkv"] = la.in_proj_qkv.weight[rows].cpu().clone()
        pack[f"h{hd}.conv"] = la.conv1d.weight[rows].cpu().clone()
        pack[f"h{hd}.z"] = la.in_proj_z.weight[zrows].cpu().clone()
        pack[f"h{hd}.out"] = la.out_proj.weight[:, zrows].cpu().clone()
        pack[f"h{hd}.b"] = la.in_proj_b.weight[vh].cpu().clone()
        pack[f"h{hd}.a"] = la.in_proj_a.weight[vh].cpu().clone()
        pack[f"h{hd}.dt"] = la.dt_bias[vh].cpu().clone()
        pack[f"h{hd}.A"] = la.A_log[vh].cpu().clone()
    for name, li, ns in [("relay0", info["relays"][0][0], [info["relays"][0][1]]), ("relay1", info["relays"][1][0], [info["relays"][1][1]]), ("ann", len(Ls) - 1, info["answer_neurons"])]:
        mlp = Ls[li].mlp
        pack[f"{name}.gate"] = mlp.gate_proj.weight[ns].cpu().clone()
        pack[f"{name}.up"] = mlp.up_proj.weight[ns].cpu().clone()
        pack[f"{name}.down"] = mlp.down_proj.weight[:, ns].cpu().clone()
    return pack


@torch.no_grad()
def apply_late(model, pack):
    """Install the launchable build from a pack. Returns an undo record."""
    dev = model.device
    Ls = layers(model)
    la = Ls[0].linear_attn
    undo = {"U": pack["U"], "slices": []}

    def put(t, index, values, cols=False):
        i = torch.as_tensor(index, device=dev)
        undo["slices"].append((t, i, cols, (t[:, i] if cols else t[i]).clone()))
        if cols:
            t[:, i] = values.to(t.dtype).to(dev)
        else:
            t[i] = values.to(t.dtype).to(dev)

    # neurons and head rows first record their originals, then the clearing runs, then the new values go in
    heads = pack["heads"].tolist()
    targets = []
    for hd in heads:
        rows, zrows, vh = _head_slices(hd)
        targets += [(la.in_proj_qkv.weight, rows, pack[f"h{hd}.qkv"], False), (la.conv1d.weight, rows, pack[f"h{hd}.conv"], False), (la.in_proj_z.weight, zrows, pack[f"h{hd}.z"], False),
                    (la.in_proj_b.weight, vh, pack[f"h{hd}.b"], False), (la.in_proj_a.weight, vh, pack[f"h{hd}.a"], False), (la.dt_bias, vh, pack[f"h{hd}.dt"], False), (la.A_log, vh, pack[f"h{hd}.A"], False)]
    relays = pack["relays"].tolist()
    neuron_sets = [("relay0", relays[0][0], [relays[0][1]]), ("relay1", relays[1][0], [relays[1][1]]), ("ann", len(Ls) - 1, pack["announcer"].tolist())]
    for name, li, ns in neuron_sets:
        mlp = Ls[li].mlp
        targets += [(mlp.gate_proj.weight, ns, pack[f"{name}.gate"], False), (mlp.up_proj.weight, ns, pack[f"{name}.up"], False)]
    for t, index, values, cols in targets:
        put(t, index, values, cols)
    # writer columns that will be overwritten are saved before the clearing touches them
    col_targets = [(la.out_proj.weight, _head_slices(hd)[1], pack[f"h{hd}.out"]) for hd in heads] + [(Ls[li].mlp.down_proj.weight, ns, pack[f"{name}.down"]) for name, li, ns in neuron_sets]
    saved_cols = [(t, torch.as_tensor(index, device=dev), t[:, torch.as_tensor(index, device=dev)].clone()) for t, index, _ in col_targets]
    undo["removed"] = clear_port(model, pack["U"].to(dev))
    for t, index, values in col_targets:
        t[:, torch.as_tensor(index, device=dev)] = values.to(t.dtype).to(dev)
    undo["cols"] = saved_cols
    return undo


@torch.no_grad()
def remove_late(model, undo):
    """Uninstall: put back what the clearing removed, then the saved rows and columns."""
    dev = model.device
    Um = undo["U"].to(dev)
    k = 0
    for layer in layers(model):
        for W in writers(layer):
            W += Um.T @ undo["removed"][k].to(dev)
            k += 1
    for t, i, saved in undo["cols"]:
        t[:, i] = saved
    for t, i, cols, saved in undo["slices"]:
        if cols:
            t[:, i] = saved
        else:
            t[i] = saved
