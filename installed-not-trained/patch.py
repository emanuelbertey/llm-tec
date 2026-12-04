"""Programs as patch files.

A patch holds only the rows and columns of the host's layer-0 attention tensors that a program changes, plus the
table needed to read its tape. Applying one returns what it overwrote, so removing it restores the original bits.
Patches for different heads touch disjoint parts of the same tensors, so they can be applied in any order.
"""
import json

import torch
from safetensors.torch import load_file, safe_open, save_file

from host import MODEL_ID, layers

TOUCHED = ["in_proj_qkv.weight", "conv1d.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight", "dt_bias", "A_log", "out_proj.weight"]


def tensors(model):
    la = layers(model)[0].linear_attn
    return {n: la.get_parameter(n) for n in TOUCHED}


def snapshot(model):
    return {n: t.detach().clone() for n, t in tensors(model).items()}


def diff(before, model):
    """What changed since the snapshot, as {tensor: (axis, index, values)}."""
    patch = {}
    for n, t in tensors(model).items():
        changed = t.detach() != before[n]
        if not changed.any():
            continue
        if t.dim() == 1:
            idx = changed.nonzero().flatten()
            patch[n] = ("rows", idx.cpu(), t.detach()[idx].cpu().clone())
            continue
        rows = changed.flatten(1).any(1).nonzero().flatten()
        cols = changed.transpose(0, 1).flatten(1).any(1).nonzero().flatten()
        if t.dim() == 2 and len(cols) < len(rows):  # only a plain matrix can be patched by columns
            patch[n] = ("cols", cols.cpu(), t.detach()[:, cols].cpu().clone())
        else:
            patch[n] = ("rows", rows.cpu(), t.detach()[rows].cpu().clone())
    return patch


@torch.no_grad()
def apply(model, patch):
    """Write the patch into the model. Returns the undo patch (the values it replaced)."""
    undo = {}
    for n, (axis, idx, values) in patch.items():
        t = tensors(model)[n]
        i = idx.to(t.device)
        if axis == "cols":
            undo[n] = (axis, idx, t[:, i].cpu().clone())
            t[:, i] = values.to(t.dtype).to(t.device)
        else:
            undo[n] = (axis, idx, t[i].cpu().clone())
            t[i] = values.to(t.dtype).to(t.device)
    return undo


def save(patch, path, prog, head):
    flat = {}
    for n, (axis, idx, values) in patch.items():
        flat[f"{n}|{axis}|index"] = idx
        flat[f"{n}|{axis}|values"] = values.contiguous()
    meta = {"base_model": MODEL_ID, "program": prog.name, "head": str(head), "halt": str(prog.halt_id),
            "tape": json.dumps([[tid, repr(key)] for key, tid in prog.tokens.items()])}
    save_file(flat, path, metadata=meta)


def load(path):
    flat = load_file(path)
    patch = {}
    for k in flat:
        n, axis, kind = k.split("|")
        if kind == "index":
            patch[n] = (axis, flat[k], flat[f"{n}|{axis}|values"])
    with safe_open(path, "pt") as f:
        meta = f.metadata()
    return patch, meta


def numbers(patch):
    return sum(v.numel() for _, _, v in patch.values())
