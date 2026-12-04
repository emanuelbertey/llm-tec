"""A programmable tape machine installed in one attention head of Qwen3.5-4B-Base, by writing weights directly.

The host has no loop over depth, but it has one over time: every token it emits is fed back in. The machine uses
that loop. Each emitted token is one step; the tape is the text itself.

A program is a table. Every tape symbol is one vocabulary token and knows three things: its column, what it
stores, and a carry. One step, at the token just emitted:
  1. WRITE   the token stores its symbol in the head's memory, in the slot of its column
             (the head is a delta-rule memory: with write strength 1 a slot is overwritten exactly)
  2. READ    it reads the slot of the column it points at, which still holds that column's symbol from the
             previous line of tape
  3. EMIT    the pair (old symbol, carry) selects one value channel; the output matrix sends that channel to the
             embedding of the token the program's table says comes next, large enough to decide the output
The gate that the model applies per value channel does the selecting: the current token opens only the channels
for the column and carry it is asking about. No MLP is used and no weights are added.

Rule (arXiv 2611.21885, "every value is written by the model's own reasoning"): no gradients, no optimizer, no
fitting. Weight values come only from reads of weights, removing projections (Gram-Schmidt over the tape
tokens' own layer-0 inputs), normalising, sorting a read statistic, and constants chosen by calculation.
"""
import math
import os

import torch
import torch.nn.functional as F

from host import OPEN, layers

DEFAULT_HEAD = 5  # the layer-0 key head that costs least to lose (explore.py); its two value heads give 256 value channels
ON = 20.0  # pre-activation that means "yes"; silu(20) = 20, silu(-20) = -4e-8
WRITE = 30.0  # logit of the write strength on tape tokens: sigmoid(30) = 1 - 1e-13
DECAY_BIAS, HOLD = 60.0, -90.0  # every token wipes the memory; tape tokens cancel the bias and keep it
KAPPA = 1e5  # size of the trash channels that point ordinary tokens away from the memory
N_TRASH = 28
REAL = 16  # key/query channels reserved for tape columns
GAMMA = 2e4  # size of the emitted token's write (the residual is ~3 at layer 0, ~150 at the end); every stray write scales with it


def remove_projections(v, basis, passes=2):
    for _ in range(passes):
        v = v - basis.T @ (basis @ v)
    return v


def orthonormal(vectors):
    basis = torch.zeros(0, vectors.shape[1], dtype=vectors.dtype)
    for v in vectors:
        v = remove_projections(v.clone(), basis)
        basis = torch.cat([basis, (v / v.norm())[None]])
    return basis


class Program:
    """tokens: {(column, symbol, carry): token id}; reads(column, symbol, carry) -> (column, carry);
    step(column, old symbol, carry) -> (new symbol, new carry) or None to halt."""

    def __init__(self, name, tokens, reads, step, halt_id):
        self.name, self.tokens, self.reads, self.step, self.halt_id = name, tokens, reads, step, halt_id
        self.columns = sorted({c for c, _, _ in tokens})
        self.symbols = {c: sorted({s for cc, s, _ in tokens if cc == c}, key=repr) for c in self.columns}
        self.carries_in = {c: sorted({reads(*t)[1] for t in tokens if reads(*t)[0] == c}, key=repr) for c in self.columns}
        # one value channel per (column read, carry brought, symbol found); a column never straddles the two value heads
        self.channel, ch = {}, 0
        for c in self.columns:
            size = len(self.carries_in[c]) * len(self.symbols[c])
            if ch < 127 < ch + size:
                ch = 128
            for carry in self.carries_in[c]:
                for s in self.symbols[c]:
                    self.channel[(c, carry, s)] = ch
                    ch += 1
        assert ch <= 255 and len(self.columns) <= REAL, "program does not fit in one head"
        self.id_to_symbol = {v: k for k, v in tokens.items()}

    def encode(self, symbols):
        return [self.halt_id if s is None else self.tokens[s] for s in symbols]

    def decode(self, token_ids):
        return [None if t == self.halt_id else self.id_to_symbol.get(t, "?") for t in token_ids]

    def simulate(self, first_line, max_tokens):
        """The program run in plain Python: the symbols it writes after the typed first line (None = halt)."""
        slots = {col: sym for col, sym, _ in first_line}
        cur, out = first_line[-1], []
        while len(out) < max_tokens:
            col, carry = self.reads(*cur)
            if col not in slots:
                break  # nothing stored there: the machine stays silent
            nxt = self.step(col, slots[col], carry)
            if nxt is None:
                out.append(None)
                break
            cur = (col, nxt[0], nxt[1])
            slots[col] = nxt[0]
            out.append(cur)
        return out


@torch.no_grad()
def install(tok, model, prog, head=DEFAULT_HEAD, verbose=True, emit=None):
    """emit: optional function token id -> residual vector. By default the head writes the next token's embedding
    itself, large (which hides the position from later layers); tape2.py passes a quiet code for a late announcer."""
    H, VH = head, 2 * head
    dev = model.device
    L0 = layers(model)[0]
    la = L0.linear_attn
    E = model.model.embed_tokens.weight
    OPEN_ID = tok.convert_tokens_to_ids(OPEN)
    tape = list(prog.tokens.values())
    # The tape alphabet is a reserved, shared namespace: every program is built to be exactly silent on every
    # reserved letter it does not use, so programs installed in other heads cannot set this one off.
    alphabet = torch.load("data/tape_alphabet.pt")
    T = sorted({t for ls in alphabet["letters"].values() for t in ls} | {OPEN_ID, prog.halt_id})
    assert set(tape) <= set(T)

    # layer-0 input is context free: x_t = input_layernorm(E[t])
    X = L0.input_layernorm(E).cpu().double()
    XT = X[T]
    # "centred" functionals also vanish on the mean input of the whole vocabulary and on the mean input of each
    # script the alphabet borrows from (group means), so ordinary text in those scripts does not look like tape
    means = torch.stack([X.mean(0)] + [X[ids].mean(0) for ids in alphabet["script_tokens"].values()])
    cache = "data/tape_priv.pt"
    saved = torch.load(cache) if os.path.exists(cache) else {}
    if saved.get("tokens") != T:
        # private direction of each reserved token: its input with all the others projected out, scaled to read 1 on itself
        P, Pc = [], []
        for i in range(len(T)):
            basis = orthonormal(torch.cat([XT[:i], XT[i + 1 :]]))
            p = remove_projections(XT[i].clone(), basis)
            P.append(p / (p @ XT[i]))
            for m in means:  # extend the basis with the group means
                m = remove_projections(m.clone(), basis)
                basis = torch.cat([basis, (m / m.norm())[None]])
            p = remove_projections(XT[i].clone(), basis)
            Pc.append(p / (p @ XT[i]))
        saved = {"tokens": T, "priv": torch.stack(P), "priv_c": torch.stack(Pc), "known": orthonormal(XT)}
        torch.save(saved, cache)
    known = saved["known"]
    priv = {t: saved["priv"][i] for i, t in enumerate(T)}
    priv_c = {t: saved["priv_c"][i] for i, t in enumerate(T)}

    def exact(targets, centred=True):
        """Functional with the given value on each listed token and 0 on every other reserved letter."""
        out = torch.zeros(X.shape[1], dtype=torch.float64)
        for t, v in targets.items():
            out += float(v) * (priv_c if centred else priv)[t]
        return out

    def switch(on):
        """ON on the listed tokens and firmly OFF (-ON, not 0) on the program's other tape tokens. A zero is only zero up
        to float32 rounding, and the head amplifies such errors by the size of the answer write; at -ON they fall where
        the activation is flat. Centred, and zero on reserved letters the program does not use: making everything
        negative by default was tried and switches the machine on for common tokens, which sit opposite the rare
        ones along the vocabulary mean."""
        on = set(on)
        return exact({t: (ON if t in on else -ON) for t in tape})

    def put(W, row, r):
        W[row] = r.to(W.dtype).to(dev)

    ids = prog.tokens  # (column, symbol, carry) -> token id
    col_slot = {c: i for i, c in enumerate(prog.columns)}

    # trash directions: the residual coordinates with the most signal across the vocabulary, blind to the tape tokens
    strongest = X.pow(2).mean(0).argsort(descending=True)[: 2 * N_TRASH].tolist()
    eye = lambda j: F.one_hot(torch.tensor(j), X.shape[1]).double()
    trash_q = [remove_projections(eye(j), known) for j in strongest[:N_TRASH]]
    trash_k = [remove_projections(eye(j), known) for j in strongest[N_TRASH:]]

    W = la.in_proj_qkv.weight
    q0, k0, v0 = H * 128, 2048 + H * 128, 4096 + VH * 128
    W[q0 : q0 + 128] = 0
    W[k0 : k0 + 128] = 0
    W[v0 : v0 + 256] = 0
    cw = la.conv1d.weight  # (8192, 1, 4): out[t] = sum_i w[i] * in[t-3+i]
    for sl in (slice(q0, q0 + 128), slice(k0, k0 + 128), slice(v0, v0 + 256)):
        cw[sl] = 0
        cw[sl, 0, 3] = 1  # look at the current token only

    # 1. WRITE address and 2. READ address: one key/query channel per tape column
    for c, slot in col_slot.items():
        put(W, k0 + slot, switch(t for (cc, _, _), t in ids.items() if cc == c))
        # a token reads the column it asks about and also its own, which it has just written: the read is then never
        # empty, so the head's normalisation cannot blow up faint residue left in a slot by ordinary text
        put(W, q0 + slot, switch(t for key, t in ids.items() if prog.reads(*key)[0] == c or key[0] == c))
    for i in range(N_TRASH):  # ordinary tokens point elsewhere; query and key trash channels are disjoint
        put(W, q0 + REAL + i, KAPPA * trash_q[i])
        put(W, q0 + REAL + N_TRASH + i, -KAPPA * trash_q[i])
        put(W, k0 + REAL + 2 * N_TRASH + i, KAPPA * trash_k[i])
        put(W, k0 + REAL + 3 * N_TRASH + i, -KAPPA * trash_k[i])
    # what a token stores: its symbol, once for every carry a later reader might bring
    for (c, carry, s), ch in prog.channel.items():
        put(W, v0 + ch, switch(t for (cc, ss, _), t in ids.items() if cc == c and ss == s))
    for ped in (127, 255):  # a pedestal in each value head, stored with every symbol
        put(W, v0 + ped, switch(tape))
    for vh in (VH, VH + 1):
        put(la.in_proj_b.weight, vh, exact({t: WRITE for t in tape}))
        put(la.in_proj_a.weight, vh, exact({t: HOLD for t in tape}))
        la.dt_bias[vh] = DECAY_BIAS
        la.A_log[vh] = 0.0
    # 3. EMIT: the current token opens the channels for the column and carry it asks about, and closes the rest
    Wz = la.in_proj_z.weight
    z0 = VH * 128
    Wz[z0 : z0 + 256] = 0
    for (c, carry, s), ch in prog.channel.items():
        row = {t: -ON for t in T}
        row.update({t: ON for key, t in ids.items() if prog.reads(*key) == (c, carry)})
        put(Wz, z0 + ch, exact(row, centred=False))  # not centred: closed on tape tokens stays closed on ordinary ones
    # the program's table, in the output matrix: (column, carry, old symbol) -> embedding of the next token
    Wo = la.out_proj.weight
    Wo[:, z0 : z0 + 256] = 0
    Ehat = F.normalize(E.cpu().double(), dim=-1)
    nw = la.norm.weight.cpu().double()
    gate_on = ON / (1 + math.exp(-ON))
    for (c, carry, s), ch in prog.channel.items():
        nxt = prog.step(c, s, carry)
        nxt_id = prog.halt_id if nxt is None else ids[(c, nxt[0], nxt[1])]
        # size of an open channel after the head's normalisation: the read holds this column's copies, the reader's own
        # copies when they sit in the same value head, and the pedestal twice. Nominal: only the direction has to be exact.
        own = c - 1 if c - 1 in prog.carries_in else prog.columns[1]
        same_head = (prog.channel[(own, prog.carries_in[own][0], prog.symbols[own][0])] < 128) == (ch < 128)
        count = 4 + len(prog.carries_in[c]) + (len(prog.carries_in[own]) if same_head else 0)
        vec = GAMMA * Ehat[nxt_id] if emit is None else emit(nxt_id)
        Wo[:, z0 + ch] = (vec / (math.sqrt(128 / count) * nw[ch % 128] * gate_on)).to(Wo.dtype).to(dev)

    info = {"tokens": T}
    if verbose:
        # Audit over the whole vocabulary (layer-0 input is context free, so this is exact): what does the head write
        # when a token arrives on an empty memory, and which ordinary tokens fail to wipe the memory?
        Wq, Wk, Wv = (W[a : a + n].cpu().double() for a, n in ((q0, 128), (k0, 128), (v0, 256)))
        Wzz, Woo = Wz[z0 : z0 + 256].cpu().double(), Wo[:, z0 : z0 + 256].cpu().double()
        wb, wa = la.in_proj_b.weight[VH].cpu().double(), la.in_proj_a.weight[VH].cpu().double()
        silu = lambda x: x * torch.sigmoid(x)
        l2 = lambda x: x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)
        leak, keeps = torch.zeros(X.shape[0], dtype=torch.float64), torch.zeros(X.shape[0], dtype=torch.float64)
        for i in range(0, X.shape[0], 16384):
            x = X[i : i + 16384]
            qh, kh = l2(silu(x @ Wq.T)), l2(silu(x @ Wk.T))
            core = (qh * kh).sum(-1, keepdim=True) * torch.sigmoid(x @ wb)[:, None] * silu(x @ Wv.T) / math.sqrt(128)
            core = core.reshape(-1, 2, 128)
            out = core * torch.rsqrt(core.pow(2).mean(-1, keepdim=True) + 1e-6) * nw
            out = out.reshape(-1, 256) * silu(x @ Wzz.T)
            leak[i : i + 16384] = (out @ Woo.T).norm(dim=-1)
            keeps[i : i + 16384] = torch.exp(-F.softplus(x @ wa + DECAY_BIAS))
        leak[T] = 0
        keeps[T] = 0
        # second case: ordinary text that happens to contain a tape letter. The ordinary token before it leaves faint
        # residue in the slots; what does the letter then write? (one letter per column, every vocabulary token before it)
        after = torch.zeros(X.shape[0], dtype=torch.float64)
        ordinary = torch.ones(X.shape[0], dtype=torch.bool)
        ordinary[T] = False
        for c in prog.columns:
            t = next(tid for key, tid in ids.items() if key[0] == c)
            xt = X[t]
            qt, vt, zt = l2(silu(xt @ Wq.T)), silu(xt @ Wv.T), silu(xt @ Wzz.T)
            for i in range(0, X.shape[0], 16384):
                x = X[i : i + 16384]
                kh = l2(silu(x @ Wk.T))
                residue = (kh @ qt)[:, None] * torch.sigmoid(x @ wb)[:, None] * silu(x @ Wv.T)  # what the slots asked about hold
                own_slot = qt[col_slot[c]] * vt  # the letter's own symbol, just written
                core = ((residue + own_slot) / math.sqrt(128)).reshape(-1, 2, 128)
                out = (core * torch.rsqrt(core.pow(2).mean(-1, keepdim=True) + 1e-6) * nw).reshape(-1, 256) * zt
                after[i : i + 16384] = torch.maximum(after[i : i + 16384], (out @ Woo.T).norm(dim=-1))
        after = after[ordinary]
        top = leak.argsort(descending=True)[:6].tolist()
        print(f"program '{prog.name}' in head {H}: {len(tape)} tape tokens, {len(prog.channel)} of 256 value channels, {len(prog.columns)} columns")
        print(f"audit over all {X.shape[0]} tokens, arriving on an empty memory (ordinary residual norm is ~3):")
        print(f"  stray write: max {leak.max():.2e}, median {leak.median():.1e}, tokens above 0.01: {(leak > 0.01).sum().item()}")
        print("  worst:", [(repr(tok.decode([t])), f"{leak[t]:.1e}") for t in top])
        print(f"  ordinary tokens that would keep more than 1% of the memory instead of wiping it: {(keeps > 0.01).sum().item()}")
        print(f"  a tape letter right after an ordinary token writes: max {after.max():.2e}, median {after.median():.1e}")
        info.update(leak=leak, keeps=keeps)
    return info


def make_program(name, module, scripts, first_letter=0):
    """Give every symbol of a program its token: column j writes in script j, using letters from first_letter on."""
    alphabet = torch.load("data/tape_alphabet.pt")
    tokens, used = {}, {}
    for col, sym, carry in module.cells():
        k = used.get(col, 0)
        tokens[(col, sym, carry)] = alphabet["letters"][scripts[col - 1]][first_letter + k]
        used[col] = k + 1
    return Program(name, tokens, module.reads, module.step, alphabet["halt"])
