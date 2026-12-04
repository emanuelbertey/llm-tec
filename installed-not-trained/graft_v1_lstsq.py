"""Install checksum(digits) = sum(digits) % 10 into Qwen3.5-4B-Base by writing weights directly.

No gradients, no optimizer, no fitting to the program's input/output pairs.
Allowed: reading weights and activations, linear algebra on the model's own tensors.

Call syntax:  <|quad_start|> d d d ... <|quad_end|>   ->  next token is the checksum digit.

Circuit (all in layer 0, existing tensors only):
  1. REGISTER   one Gated-DeltaNet head (key head H, value head 2H) is taken over as an accumulator.
                OPEN clears it, each digit adds its value, CLOSE adds a reference 1 and reads it out.
                The head writes  ALPHA*sum*u1 + ALPHA_REF*u2  into the residual stream at CLOSE.
  2. COMPARE    290 MLP neurons turn sum into sum % 10 with a staircase: neuron pair k switches on
                when sum >= k and swaps the answer direction from digit (k-1)%10 to digit k%10.
  3. ANSWER     the staircase writes a large vector along the unembedding of the answer digit.
"""
import math

import torch
import torch.nn.functional as F

from host import CLOSE, DIGIT_IDS, OPEN, layers

H = 5  # cheapest layer-0 key head to lose (explore.py)
VH = 2 * H
MAXSUM = 144  # 16 digits
BETA = 1e-6  # write strength; small so the delta rule's running average behaves like a sum
ALPHA, ALPHA_REF = 400.0, 40000.0
K_SHARP, M_OFF, GAMMA = 600.0, 12000.0, 300.0
Z_ON, Z_OFF = 20.0, -40.0


def silu_inv(t):
    """y >= 0 with y*sigmoid(y) = t (bisection on a monotone 1-D function)."""
    lo, hi = 0.0, t + 2.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if mid / (1 + math.exp(-mid)) < t:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@torch.no_grad()
def apply_graft(tok, model, neuron_order, m2hat, verbose=True):
    dev = model.device
    L0 = layers(model)[0]
    la, mlp = L0.linear_attn, L0.mlp
    E = model.model.embed_tokens.weight
    OPEN_ID, CLOSE_ID = tok.convert_tokens_to_ids(OPEN), tok.convert_tokens_to_ids(CLOSE)
    T = DIGIT_IDS + [OPEN_ID, CLOSE_ID]  # the tokens the program is defined on

    # layer-0 input is context free: x_t = input_layernorm(E[t]). Work in float64 on CPU.
    X = L0.input_layernorm(E).cpu().double()
    XT = X[T]
    GT_inv = torch.linalg.inv(XT @ XT.T)
    G = torch.zeros(X.shape[1], X.shape[1], dtype=torch.float64)
    for i in range(0, X.shape[0], 16384):
        G += X[i : i + 16384].T @ X[i : i + 16384]
    G_inv = torch.linalg.inv(G + 1e-3 * torch.eye(G.shape[0], dtype=torch.float64))
    r_const = G_inv @ X.sum(0)  # linear functional closest to "1 on every token"

    def exact(targets, base=None):
        """Linear functional hitting exact values on the known tokens, minimum change from `base`."""
        y = torch.tensor([float(targets[t]) for t in T], dtype=torch.float64)
        r0 = torch.zeros(X.shape[1], dtype=torch.float64) if base is None else base
        return r0 + XT.T @ (GT_inv @ (y - XT @ r0))

    def detector(targets, off):
        """Exact on the known tokens, about `off` on every other token in the vocabulary."""
        return exact(targets, base=off * r_const)

    def put(W, row, r):
        W[row] = r.to(W.dtype).to(dev)

    dig = lambda f: {t: f(i) for i, t in enumerate(DIGIT_IDS)}

    # ---------------- 1. REGISTER ----------------
    W = la.in_proj_qkv.weight
    q0, k0, v0 = H * 128, 2048 + H * 128, 4096 + VH * 128
    W[q0 : q0 + 128] = 0
    W[k0 : k0 + 128] = 0
    W[v0 : v0 + 256] = 0
    cw = la.conv1d.weight  # (8192, 1, 4): out[t] = sum_i w[i] * in[t-3+i]
    for sl in (slice(q0, q0 + 128), slice(k0, k0 + 128), slice(v0, v0 + 256)):
        cw[sl] = 0
        cw[sl, 0, 3] = 1  # look at the current token only
    # query: only CLOSE reads the register
    put(W, q0, detector({**dig(lambda i: 0.0), OPEN_ID: 0.0, CLOSE_ID: 20.0}, Z_OFF))
    # key: every program token uses the same slot
    put(W, k0, exact({t: 20.0 for t in T}))
    # value channel 0: the digit's value; channel 1: a reference 1 written by CLOSE
    put(W, v0 + 0, exact({**dig(lambda i: silu_inv(float(i))), OPEN_ID: 0.0, CLOSE_ID: 0.0}))
    put(W, v0 + 1, exact({**dig(lambda i: 0.0), OPEN_ID: 0.0, CLOSE_ID: silu_inv(1.0)}))
    # write strength beta = sigmoid(b): tiny on program tokens, ~0 elsewhere
    put(la.in_proj_b.weight, VH, detector({t: math.log(BETA / (1 - BETA)) for t in T}, -30.0))
    # decay: OPEN wipes the register, nothing else does
    put(la.in_proj_a.weight, VH, exact({**dig(lambda i: 0.0), CLOSE_ID: 0.0, OPEN_ID: 70.0}))
    la.dt_bias[VH] = -40.0
    la.A_log[VH] = 0.0
    # output gate: open at CLOSE only
    Wz = la.in_proj_z.weight
    z0 = VH * 128
    Wz[z0 : z0 + 256] = 0
    zrow = detector({**dig(lambda i: Z_OFF), OPEN_ID: Z_OFF, CLOSE_ID: Z_ON}, Z_OFF)
    put(Wz, z0 + 0, zrow)
    put(Wz, z0 + 1, zrow)

    # write directions: the two directions the rest of layer-0 attention writes to least
    Wo = la.out_proj.weight
    o0 = VH * 128
    Wo[:, o0 : o0 + 256] = 0
    U, S, _ = torch.linalg.svd(Wo.cpu().double(), full_matrices=False)
    B = U[:, -8:]  # quietest 8 output directions
    e_close = E[CLOSE_ID].cpu().double()
    B = B - torch.outer(e_close, e_close @ B) / (e_close @ e_close)  # also blind to CLOSE's own embedding
    # the MLP sees D*resid/rms with D = 1 + norm weight; stay off coordinates where D is ~0 (the MLP is blind there)
    D = (1.0 + L0.post_attention_layernorm.weight).cpu().double()
    good = (D.abs() > 0.05).double()
    Qb, _ = torch.linalg.qr(B * good[:, None])
    u1, u2 = Qb[:, 0], Qb[:, 1]
    # at CLOSE: register = BETA*(sum, 1); output = register/sqrt(128) * 1000 (norm in its eps regime) * norm.weight * silu(Z_ON)
    unit = BETA / math.sqrt(128) * 1000.0 * (Z_ON / (1 + math.exp(-Z_ON)))
    nw = la.norm.weight.cpu().double()
    Wo[:, o0 + 0] = (ALPHA / (unit * nw[0]) * u1).to(Wo.dtype).to(dev)
    Wo[:, o0 + 1] = (ALPHA_REF / (unit * nw[1]) * u2).to(Wo.dtype).to(dev)

    # ---------------- 2+3. COMPARE and ANSWER ----------------
    Dsafe = torch.where(good.bool(), D, torch.ones_like(D))
    d1, d2 = u1 / Dsafe, u2 / Dsafe  # MLP input is D*resid/rms, so d_i reads the u_i coordinate (u_i is 0 where D~0)
    assert abs((d1 @ (D * u1)).item() - 1) < 1e-9 and abs((d1 @ (D * u2)).item()) < 1e-9
    mh = m2hat.double()
    f = mh - (mh @ (D * u1)) * d1 - (mh @ (D * u2)) * d2  # "ordinary position" detector, blind to the register write
    Ehat = F.normalize(E[DIGIT_IDS].cpu().double(), dim=-1)
    idx = neuron_order[: 2 * (MAXSUM + 1)].tolist()
    ratio = ALPHA / ALPHA_REF
    for k in range(MAXSUM + 1):
        a, b = idx[2 * k], idx[2 * k + 1]
        w = Ehat[0] if k == 0 else Ehat[k % 10] - Ehat[(k - 1) % 10]
        put(mlp.gate_proj.weight, a, K_SHARP * (d1 - ratio * (k - 0.75) * d2) - M_OFF * f)
        put(mlp.gate_proj.weight, b, K_SHARP * (d1 - ratio * (k - 0.25) * d2) - M_OFF * f)
        put(mlp.up_proj.weight, a, d2)
        put(mlp.up_proj.weight, b, d2)
        mlp.down_proj.weight[:, a] = (GAMMA * w).to(Wo.dtype).to(dev)
        mlp.down_proj.weight[:, b] = (-GAMMA * w).to(Wo.dtype).to(dev)

    info = {"u1": u1, "u2": u2, "d1": d1, "d2": d2, "f": f, "sv_tail": S[-8:].tolist(), "D_minabs": D.abs().min().item(), "D_masked": int((1 - good).sum().item())}
    if verbose:
        resp = X @ zrow
        qresp = X @ (W[q0].cpu().double())
        vs = X.shape[0]
        print(f"smallest out_proj singular values {[round(s, 4) for s in info['sv_tail']]} (largest {S[0]:.2f}); min|D| {info['D_minabs']:.3f}, coordinates masked {info['D_masked']}")
        print(f"output gate over vocab: CLOSE {resp[CLOSE_ID]:.1f}; others median {resp.median():.1f}, max {torch.cat([resp[:CLOSE_ID], resp[CLOSE_ID+1:]]).max():.1f}; share > -10: {(resp > -10).sum().item() - 1}/{vs}")
        print(f"query over vocab: CLOSE {qresp[CLOSE_ID]:.1f}; share > -10 (excluding program tokens): {((qresp > -10).sum().item() - len(T))}/{vs}")
        both = ((resp > -10) & (qresp > -10)).sum().item() - 1
        print(f"tokens where both the gate and the query could leak: {both}")
    return info
