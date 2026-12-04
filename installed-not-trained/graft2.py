"""Two-stage version of the checksum edit, so the host can still see its own calls.

graft.py writes the answer at layer 0 with a size of millions. That decides the output, but it also drowns out
everything layers 1..31 do at the CLOSE token, and the host can no longer learn the call syntax from examples.
Here the middle of the network is left alone:

  layer 0    REGISTER  the same accumulator head as graft.py, but it only whispers: sum/100 and a reference 1
                       into two residual coordinates (the "port").
  all layers CHANNEL   the port coordinates are removed from every other writer in the network (the paper's
                       W - u u^T W with u a coordinate axis), so the whisper reaches the end unchanged.
  layers 29, 30  RELAYS  one MLP neuron each squares the reference into a further coordinate. Ordinary tokens carry
                       only their small embedding entry there, so squaring widens the gap between "call" and "not a call".
  layer 31   ANSWER    the staircase (sum -> sum % 10 -> digit embedding), multiplied by the relay line, writes the
                       answer large enough to decide the output. Nothing reads the residual after this point.

Same rule as graft.py: no gradients, no fitting; reads, sorting a read, projection removal, calculated constants.
"""
import math

import torch
import torch.nn.functional as F

from graft import BETA, DECAY_BIAS, HOLD, KAPPA, MAXSUM, N_TRASH, Z_ON, H, VH, orthonormal, remove_projections, silu_inv
from host import CLOSE, DIGIT_IDS, OPEN, layers

REF = 0.5  # size of the reference whisper (the residual at layer 0 is ~3)
ALPHA = REF / 100  # size of one unit of sum
K_RELAY = 20.0
K_STAIR = 1e5  # sharpness of the last-layer staircase
ANSWER = 2e4  # wanted size of the answer write at a typical last-layer residual norm


def writers(layer):
    attn = layer.linear_attn.out_proj if hasattr(layer, "linear_attn") else layer.self_attn.o_proj
    return [attn.weight, layer.mlp.down_proj.weight]


@torch.no_grad()
def apply_graft2(tok, model, order_last, verbose=True):
    dev = model.device
    Ls = layers(model)
    L0, Lr1, Lr2, La = Ls[0], Ls[-3], Ls[-2], Ls[-1]
    la = L0.linear_attn
    E = model.model.embed_tokens.weight
    OPEN_ID, CLOSE_ID = tok.convert_tokens_to_ids(OPEN), tok.convert_tokens_to_ids(CLOSE)
    T = DIGIT_IDS + [OPEN_ID, CLOSE_ID]

    # ---------------- CHANNEL: pick three coordinates and clear them from every writer ----------------
    # four coordinates, the cheapest to clear on ordinary text (explore7.py: clear each candidate, read the cost, sort)
    C1, C2, P2, P3 = torch.load("data/port.pt")["port"]
    for layer in Ls:
        for W in writers(layer):
            W[[C1, C2, P2, P3]] = 0
    Da = (1 + La.post_attention_layernorm.weight).float().cpu().double()

    # ---------------- REGISTER (layer 0, as in graft.py) ----------------
    X = L0.input_layernorm(E).cpu().double()
    XT = X[T]
    known = orthonormal(list(XT))
    priv = {}
    for i, t in enumerate(T):
        p = remove_projections(XT[i].clone(), orthonormal([XT[j] for j in range(len(T)) if j != i]))
        priv[t] = p / (p @ XT[i])
    exact = lambda targets: sum(float(v) * priv[t] for t, v in targets.items())
    dig = lambda f: {t: f(i) for i, t in enumerate(DIGIT_IDS)}

    def put(W, row, r):
        W[row] = r.to(W.dtype).to(dev)

    strongest = X.pow(2).mean(0).argsort(descending=True)[: 2 * N_TRASH].tolist()
    eye = lambda j: F.one_hot(torch.tensor(j), X.shape[1]).double()
    trash_q = [remove_projections(eye(j), known) for j in strongest[:N_TRASH]]
    trash_k = [remove_projections(eye(j), known) for j in strongest[N_TRASH:]]
    W = la.in_proj_qkv.weight
    q0, k0, v0 = H * 128, 2048 + H * 128, 4096 + VH * 128
    W[q0 : q0 + 128] = 0
    W[k0 : k0 + 128] = 0
    W[v0 : v0 + 256] = 0
    cw = la.conv1d.weight
    for sl in (slice(q0, q0 + 128), slice(k0, k0 + 128), slice(v0, v0 + 256)):
        cw[sl] = 0
        cw[sl, 0, 3] = 1
    put(W, q0, exact({CLOSE_ID: 20.0}))
    put(W, k0, exact({t: 20.0 for t in T}))
    for i in range(N_TRASH):
        put(W, q0 + 1 + i, KAPPA * trash_q[i])
        put(W, q0 + 1 + N_TRASH + i, -KAPPA * trash_q[i])
        put(W, k0 + 64 + i, KAPPA * trash_k[i])
        put(W, k0 + 64 + N_TRASH + i, -KAPPA * trash_k[i])
    put(W, v0 + 0, exact(dig(lambda i: silu_inv(float(i)))))
    put(W, v0 + 1, exact({CLOSE_ID: silu_inv(1.0)}))
    put(la.in_proj_b.weight, VH, exact({t: math.log(BETA / (1 - BETA)) for t in T}))
    put(la.in_proj_a.weight, VH, exact({**dig(lambda i: HOLD), CLOSE_ID: HOLD}))
    la.dt_bias[VH] = DECAY_BIAS
    la.A_log[VH] = 0.0
    Wz = la.in_proj_z.weight
    z0 = VH * 128
    Wz[z0 : z0 + 256] = 0
    zrow = exact({**dig(lambda i: -Z_ON), OPEN_ID: -Z_ON, CLOSE_ID: Z_ON})
    put(Wz, z0 + 0, zrow)
    put(Wz, z0 + 1, zrow)
    # the whisper: at CLOSE the port reads exactly (ALPHA * sum, REF); the token's own embedding entries are cancelled
    Wo = la.out_proj.weight
    Wo[:, z0 : z0 + 256] = 0
    unit = BETA / math.sqrt(128) * 1000.0 * (Z_ON / (1 + math.exp(-Z_ON)))
    nw = la.norm.weight.cpu().double()
    e_close = E[CLOSE_ID].cpu().double()
    Wo[C1, z0 + 0] = ALPHA / (unit * float(nw[0]))
    Wo[C1, z0 + 1] = -float(e_close[C1]) / (unit * float(nw[1]))
    Wo[C2, z0 + 1] = (REF - float(e_close[C2])) / (unit * float(nw[1]))

    # ---------------- RELAYS (layers 29 and 30): each writes about (its input)^2 into the next line ----------------
    # Ordinary tokens carry only a small embedding entry on the port, so every squaring widens the gap between
    # "call" and "not a call". Two relays let the whisper at layer 0 be half as loud.
    relays = []
    for layer, src, dst, sharp in ((Lr1, C2, P2, K_RELAY), (Lr2, P2, P3, 1.0)):
        D = (1 + layer.post_attention_layernorm.weight).float().cpu().double()
        n = layer.mlp.down_proj.weight.float().norm(dim=0).argmin().item()  # the neuron that writes least
        for Wm in (layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight):
            Wm[n] = 0
        layer.mlp.gate_proj.weight[n, src] = sharp / float(D[src])
        layer.mlp.up_proj.weight[n, src] = 1.0 / float(D[src])
        layer.mlp.down_proj.weight[:, n] = 0
        layer.mlp.down_proj.weight[dst, n] = 1.0
        relays.append(n)

    # ---------------- ANSWER (layer 31): staircase on the port, multiplied by the relay line ----------------
    d1, d2, dp = eye(C1) / Da[C1], eye(C2) / Da[C2], eye(P3) / Da[P3]
    Ehat = F.normalize(E[DIGIT_IDS].cpu().double(), dim=-1)
    idx = order_last[: 2 * (MAXSUM + 1)].tolist()
    ratio = ALPHA / REF
    # typical sizes: residual norm ~55 at the last layers, so y = r * 50.6 / 55
    silu = lambda v: v / (1 + math.exp(-v))
    y2 = REF * 0.92
    p2 = silu(K_RELAY * y2) * y2
    p3 = silu(p2 * 0.92) * p2 * 0.92
    typical = K_STAIR * 0.5 * ratio * y2 * (p3 * 0.92)
    gain = ANSWER / typical
    mlp = La.mlp
    for k in range(MAXSUM + 1):
        a, b = idx[2 * k], idx[2 * k + 1]
        w = Ehat[0] if k == 0 else Ehat[k % 10] - Ehat[(k - 1) % 10]
        put(mlp.gate_proj.weight, a, K_STAIR * (d1 - ratio * (k - 0.75) * d2))
        put(mlp.gate_proj.weight, b, K_STAIR * (d1 - ratio * (k - 0.25) * d2))
        put(mlp.up_proj.weight, a, dp)
        put(mlp.up_proj.weight, b, dp)
        mlp.down_proj.weight[:, a] = (gain * w).to(Wo.dtype).to(dev)
        mlp.down_proj.weight[:, b] = (-gain * w).to(Wo.dtype).to(dev)
    if verbose:
        print(f"port coordinates {C1}, {C2}, relay lines {P2}, {P3}; relay neurons {relays}; answer gain {gain:.3f}")
    return {"port": (C1, C2, P3), "answer_neurons": idx}
