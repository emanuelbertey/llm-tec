"""Install checksum(digits) = sum(digits) % 10 into Qwen3.5-4B-Base by writing weights directly.

Rule (arXiv 2611.21885, "every value is written by the model's own reasoning"): no gradients, no
optimizer, no fitting of any kind (no least squares, no SVD, no search over candidate edits).
Only these operations produce weight values:
  - reads of weights and of hidden states, means of groups of them, sorting a read statistic
  - removing the projection of one vector on another (the paper's W - u u^T W primitive), normalising
  - scalar arithmetic and constants chosen by calculation

Call syntax:  <|quad_start|> d d d ... <|quad_end|>   ->  next token is the checksum digit.

Circuit (all in layer 0, existing tensors only):
  1. REGISTER   one Gated-DeltaNet head (key head H, value head 2H) becomes an accumulator.
                OPEN clears it, each digit adds its value, CLOSE adds a reference 1 and reads it out,
                writing ALPHA*sum into residual coordinate C1 and ALPHA_REF into coordinate C2.
                Protection from ordinary text uses the head's own machinery, not a token classifier:
                  - keys and queries are L2-normalised, so "trash" channels that are zero on the call
                    tokens and large on everything else point other tokens away from the register
                  - the decay bias wipes the register on every token except digits and CLOSE
  2. COMPARE    290 MLP neurons turn sum into sum % 10 with a staircase: neuron pair k switches on
                when sum >= k and swaps the answer direction from digit (k-1)%10 to digit k%10.
  3. ANSWER     the staircase writes a large vector along the unembedding of the answer digit.
"""
import math

import torch
import torch.nn.functional as F

from host import CLOSE, DIGIT_IDS, OPEN, layers

H = 5  # cheapest layer-0 key head to lose (explore.py: ablation on ordinary text)
VH = 2 * H
MAXSUM = 144  # 16 digits
BETA = 1e-6  # write strength; small so the delta rule's running average behaves like a sum
ALPHA, ALPHA_REF = 400.0, 40000.0
K_SHARP, M_OFF, GAMMA = 600.0, 12000.0, 300.0
Z_ON = 20.0
KAPPA = 1e4  # size of the trash channels
N_TRASH = 31  # trash directions per side (each uses a + and a - channel)
DECAY_BIAS, HOLD = 30.0, -80.0
# Tried and not enough (off unless c_dir is passed): the answer write is millions of times larger than the
# residual, so it hides the CLOSE token from layers 1..31 and the host cannot see its own earlier calls. Mixing
# the host's mean CLOSE residual (explore3.py) into the write makes the position look like CLOSE again, but every
# later layer's work at that position is still drowned out, and the host still does not learn to close the call.
CLOSE_MIX = 2.0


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


def remove_projections(v, basis, passes=2):
    for _ in range(passes):
        for b in basis:
            v = v - (v @ b) * b
    return v


def orthonormal(vectors):
    basis = []
    for v in vectors:
        v = remove_projections(v.clone(), basis)
        basis.append(v / v.norm())
    return basis


@torch.no_grad()
def apply_graft(tok, model, neuron_order, m2hat, c_dir=None, verbose=True):
    dev = model.device
    L0 = layers(model)[0]
    la, mlp = L0.linear_attn, L0.mlp
    E = model.model.embed_tokens.weight
    OPEN_ID, CLOSE_ID = tok.convert_tokens_to_ids(OPEN), tok.convert_tokens_to_ids(CLOSE)
    T = DIGIT_IDS + [OPEN_ID, CLOSE_ID]  # the tokens the program is defined on

    # layer-0 input is context free: x_t = input_layernorm(E[t])
    X = L0.input_layernorm(E).cpu().double()
    XT = X[T]
    known = orthonormal(list(XT))
    # private direction of each call token: its input with the other 11 projected out, scaled to read 1 on itself
    priv = {}
    for i, t in enumerate(T):
        p = remove_projections(XT[i].clone(), orthonormal([XT[j] for j in range(len(T)) if j != i]))
        priv[t] = p / (p @ XT[i])

    def exact(targets):
        """Functional with the given value on each call token (0 if not listed)."""
        return sum(float(v) * priv[t] for t, v in targets.items())

    def put(W, row, r):
        W[row] = r.to(W.dtype).to(dev)

    dig = lambda f: {t: f(i) for i, t in enumerate(DIGIT_IDS)}
    # trash directions: the residual coordinates that carry the most signal across the vocabulary, blind to call tokens
    strongest = X.pow(2).mean(0).argsort(descending=True)[: 2 * N_TRASH].tolist()
    eye = lambda j: F.one_hot(torch.tensor(j), X.shape[1]).double()
    trash_q = [remove_projections(eye(j), known) for j in strongest[:N_TRASH]]
    trash_k = [remove_projections(eye(j), known) for j in strongest[N_TRASH:]]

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
    # query channel 0: only CLOSE asks for the register. Channels 1..62: trash, so other tokens ask elsewhere.
    put(W, q0, exact({CLOSE_ID: 20.0}))
    for i, w in enumerate(trash_q):
        put(W, q0 + 1 + i, KAPPA * w)
        put(W, q0 + 1 + N_TRASH + i, -KAPPA * w)
    # key channel 0: every call token addresses the register. Channels 64..125: trash (disjoint from the query's).
    put(W, k0, exact({t: 20.0 for t in T}))
    for i, w in enumerate(trash_k):
        put(W, k0 + 64 + i, KAPPA * w)
        put(W, k0 + 64 + N_TRASH + i, -KAPPA * w)
    # value channel 0: the digit's value; channel 1: a reference 1 written by CLOSE
    put(W, v0 + 0, exact(dig(lambda i: silu_inv(float(i)))))
    put(W, v0 + 1, exact({CLOSE_ID: silu_inv(1.0)}))
    # write strength beta = sigmoid(b), tiny on call tokens
    put(la.in_proj_b.weight, VH, exact({t: math.log(BETA / (1 - BETA)) for t in T}))
    # decay: the bias wipes the register at every token; digits and CLOSE cancel the bias and hold it
    put(la.in_proj_a.weight, VH, exact({**dig(lambda i: HOLD), CLOSE_ID: HOLD}))
    la.dt_bias[VH] = DECAY_BIAS
    la.A_log[VH] = 0.0
    # output gate: open at CLOSE
    Wz = la.in_proj_z.weight
    z0 = VH * 128
    Wz[z0 : z0 + 256] = 0
    zrow = exact({**dig(lambda i: -Z_ON), OPEN_ID: -Z_ON, CLOSE_ID: Z_ON})
    put(Wz, z0 + 0, zrow)
    put(Wz, z0 + 1, zrow)

    # write coordinates: two residual coordinates the rest of layer-0 attention writes to least (a read, then a sort)
    Wo = la.out_proj.weight
    o0 = VH * 128
    Wo[:, o0 : o0 + 256] = 0
    D = (1.0 + L0.post_attention_layernorm.weight).cpu().double()  # the MLP sees D*resid/rms
    row_norm = Wo.cpu().double().norm(dim=1)
    row_norm[(D - 1).abs() > 0.1] = float("inf")
    C1, C2 = row_norm.argsort()[:2].tolist()
    # at CLOSE: register = BETA*(sum, 1); output = register/sqrt(128) * 1000 (norm in its eps regime) * norm.weight * silu(Z_ON)
    unit = BETA / math.sqrt(128) * 1000.0 * (Z_ON / (1 + math.exp(-Z_ON)))
    nw = la.norm.weight.cpu().double()
    Wo[C1, o0 + 0] = ALPHA / (unit * nw[0])
    Wo[C2, o0 + 1] = ALPHA_REF / (unit * nw[1])

    # ---------------- 2+3. COMPARE and ANSWER ----------------
    u1, u2 = eye(C1), eye(C2)
    d1, d2 = u1 / D[C1], u2 / D[C2]  # read the two write coordinates out of the MLP input
    f = m2hat.double().clone()  # mean MLP input on ordinary text: an "ordinary position" signal
    f[C1] = 0
    f[C2] = 0  # blind to the register's write
    Ehat = F.normalize(E[DIGIT_IDS].cpu().double(), dim=-1)
    idx = neuron_order[: 2 * (MAXSUM + 1)].tolist()
    ratio = ALPHA / ALPHA_REF
    for k in range(MAXSUM + 1):
        a, b = idx[2 * k], idx[2 * k + 1]
        w = Ehat[0] if k == 0 else Ehat[k % 10] - Ehat[(k - 1) % 10]
        if k == 0 and c_dir is not None:  # pair 0 is on at every CLOSE: it also keeps the token recognisable
            w = w + CLOSE_MIX * c_dir.double()
        put(mlp.gate_proj.weight, a, K_SHARP * (d1 - ratio * (k - 0.75) * d2) - M_OFF * f)
        put(mlp.gate_proj.weight, b, K_SHARP * (d1 - ratio * (k - 0.25) * d2) - M_OFF * f)
        put(mlp.up_proj.weight, a, d2)
        put(mlp.up_proj.weight, b, d2)
        mlp.down_proj.weight[:, a] = (GAMMA * w).to(Wo.dtype).to(dev)
        mlp.down_proj.weight[:, b] = (-GAMMA * w).to(Wo.dtype).to(dev)

    info = {"u1": u1, "u2": u2, "f": f, "C": (C1, C2)}
    if verbose:
        # Exact leak audit over the whole vocabulary. Layer-0 input is context free, so for every token we can
        # compute what the head writes when that token arrives after ordinary text (register wiped by the decay bias).
        Wq, Wk = W[q0 : q0 + 128].cpu().double(), W[k0 : k0 + 128].cpu().double()
        silu = lambda x: x * torch.sigmoid(x)
        l2 = lambda x: x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)
        leak = torch.zeros(X.shape[0], dtype=torch.float64)
        qh0 = torch.zeros_like(leak)
        Wv, wb = W[v0 : v0 + 2].cpu().double(), la.in_proj_b.weight[VH].cpu().double()
        scale = torch.tensor([ALPHA / (unit * nw[0]), ALPHA_REF / (unit * nw[1])], dtype=torch.float64)
        for i in range(0, X.shape[0], 32768):
            x = X[i : i + 32768]
            qh, kh = l2(silu(x @ Wq.T)), l2(silu(x @ Wk.T))
            core = (qh * kh).sum(-1, keepdim=True) * torch.sigmoid(x @ wb)[:, None] * silu(x @ Wv.T) / math.sqrt(128)
            out = core * torch.rsqrt(core.pow(2).sum(-1, keepdim=True) / 128 + 1e-6) * nw[:2] * silu(x @ zrow)[:, None]
            leak[i : i + 32768] = (out * scale).norm(dim=-1)
            qh0[i : i + 32768] = qh[:, 0].abs()
        leak[T] = 0
        top = leak.argsort(descending=True)[:8].tolist()
        print(f"write coordinates {C1}, {C2}; query at CLOSE points at the register with weight {qh0[CLOSE_ID]:.6f}")
        print(f"leak audit over all {X.shape[0]} tokens (size of the stray write; ordinary residual norm is ~2.5):")
        print(f"  max {leak.max():.2e}; tokens above 0.01: {(leak > 0.01).sum().item()}; above 1e-4: {(leak > 1e-4).sum().item()}; median {leak.median():.1e}")
        print("  worst tokens:", [(repr(tok.decode([t])), f"{leak[t]:.1e}") for t in top])
        info["leak"] = leak
    return info
