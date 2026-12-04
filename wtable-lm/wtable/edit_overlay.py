"""wsp_v2: precise runtime fact-edit overlay (no gradient; weights and tables untouched). Works on T and on B.

Why (diagnosis of the earlier table-rule edits, edit_wbe method 'wsp'): PHRASE keys = last 8 tokens, of which the QA
template '?\\nAnswer:' takes 6, so keys keep ~2 question tokens and collide across facts; PAIR keys compress the
subject to one rarest token -> a coarse concept id (zero-SVD rare tokens all fall into concept 0), match anywhere in a
12-token window, chain (c_subj, c(y_k)) -> y_k+1 globally, carry a x12-14 override, and also feed the mid-layer
Engram. Result: loc keep 48% (PHRASE only) .. 6% (all rules) at 500 edits, val BPB +0.07 at 10k.

Overlay design (one fact = subject, relation, answer):
  1. Trigger = exact multi-token subject span (case-sensitive, with/without leading space) inside the last W tokens
     of the current document. No span -> nothing happens (exact zero drift).
  2. Gate = cosine between the model's own final hidden state at the current position and the hidden state stored at
     edit time (last position of 'Question: {update}\\nAnswer:'), optionally centred by a fixed mean hidden of QA
     prompts. Among candidate facts whose span is present, the best cosine >= tau fires.
  3. Emission = the fired fact's answer tokens + '\\n', chained by state: at position p+i the next answer token is
     forced only while the generated tokens p+1..p+i equal answer[:i] (no global chaining rules).
  4. Injection = output logits only (target logit raised to row max + margin); the Engram/tables are not touched.
Edits with the same (subject, relation) replace the earlier one.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Fact:
    skey: tuple
    spans: list            # list[tuple[int, ...]] subject token spans
    ans: list              # answer token ids incl. trailing newline
    k: torch.Tensor        # [D] normalized key (float32, on device)


class EditOverlay:
    def __init__(self, d_model: int, device, eos_id: int, tau: float = 0.5, margin: float = 3.0, window: int = 64,
                 mu: torch.Tensor | None = None, starts_alnum=None, ends_alnum=None):
        self.dev, self.eos = device, int(eos_id)
        self.tau, self.margin, self.window = float(tau), float(margin), int(window)
        self.mu = None if mu is None else mu.to(device=device, dtype=torch.float32)
        self.facts: list[Fact | None] = []
        self.by_skey: dict[tuple, int] = {}
        self.first: dict[int, list[tuple[tuple, int]]] = {}   # first span token -> [(span, fact idx)]
        self._k_rows: list[torch.Tensor] = []
        self._K = torch.zeros((0, d_model), device=device)
        # word boundaries: a span must not continue a word on the left or right (subword-internal matches)
        self.starts_alnum, self.ends_alnum = starts_alnum, ends_alnum
        self.max_ans = 1
        self._boost = None      # full-forward cache: (rows, pos, tok) tensors
        self._hist = None       # decode: per row list of (fire pos, fact idx)
        self.stats = {"fires": 0, "emits": 0}

    # ------------------------------------------------------------------ building
    def _norm(self, h: torch.Tensor) -> torch.Tensor:
        h = h.to(torch.float32)
        if self.mu is not None:
            h = h - self.mu
        return h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def add(self, skey: tuple, spans: list, ans: list, h_edit: torch.Tensor):
        k = self._norm(h_edit.to(self.dev))
        old = self.by_skey.get(skey)
        if old is not None:  # replace: drop the old fact from the span index
            for sp in self.facts[old].spans:
                self.first[sp[0]] = [(s, i) for s, i in self.first.get(sp[0], []) if i != old]
            self.facts[old] = None
        idx = len(self.facts)
        self.facts.append(Fact(skey, spans, ans, k))
        self.by_skey[skey] = idx
        for sp in spans:
            self.first.setdefault(sp[0], []).append((sp, idx))
        self._k_rows.append(k)
        self.max_ans = max(self.max_ans, len(ans))

    def __len__(self):
        return len(self.by_skey)

    @property
    def K(self) -> torch.Tensor:
        if self._k_rows:
            self._K = torch.cat([self._K, torch.stack(self._k_rows)], dim=0)
            self._k_rows = []
        return self._K

    # ------------------------------------------------------------------ matching
    def _occurrences(self, row: list[int], lo: int = 0) -> list[tuple[int, int]]:
        """(end position, fact idx) of every subject span occurrence starting at >= lo."""
        occ = []
        for s in range(lo, len(row)):
            for sp, i in self.first.get(row[s], ()):
                e = s + len(sp)
                if e <= len(row) and tuple(row[s:e]) == sp:
                    if self.starts_alnum is not None and (
                            (s > 0 and self.starts_alnum[sp[0]] and self.ends_alnum[row[s - 1]]) or
                            (e < len(row) and self.ends_alnum[sp[-1]] and self.starts_alnum[row[e]])):
                        continue
                    occ.append((e - 1, i))
        return occ

    def _fires_row(self, row: list[int], hid: torch.Tensor, positions: range) -> list[tuple[int, int]]:
        """Fires (pos, fact) for one row; hid [len(positions) or T, D] indexed by position - positions.start."""
        if not self.first:
            return []
        lo = max(0, positions.start - self.window)
        occ = self._occurrences(row, lo)
        if not occ:
            return []
        last_eos = [-1] * len(row)
        le = -1
        for t, x in enumerate(row):
            if x == self.eos:
                le = t
            last_eos[t] = le
        cand_pos, cand_f = [], []
        for p in positions:
            fs = {i for e, i in occ if p - self.window < e <= p and e > last_eos[p] and self.facts[i] is not None}
            for i in fs:
                cand_pos.append(p)
                cand_f.append(i)
        if not cand_pos:
            return []
        hp = self._norm(hid[torch.tensor([p - positions.start for p in cand_pos], device=hid.device)])
        cos = (hp * self.K[torch.tensor(cand_f, device=self.dev)]).sum(-1).tolist()
        best: dict[int, tuple[float, int]] = {}
        for p, i, c in zip(cand_pos, cand_f, cos):
            if c >= self.tau and (p not in best or c > best[p][0]):
                best[p] = (c, i)
        self.stats["fires"] += len(best)
        return sorted((p, ci[1]) for p, ci in best.items())

    def _emit(self, row: list[int], fires: list[tuple[int, int]], q: int) -> int | None:
        """Token forced at position q (predicting q+1): continue the oldest chain still consistent with the tokens
        emitted so far (an answer in progress beats a fresh fire), else start a chain fired exactly at q."""
        fresh = None
        for p, i in sorted(fires):
            n = q - p
            ans = self.facts[i].ans if self.facts[i] is not None else None
            if ans is None or n < 0 or n >= len(ans):
                continue
            if n == 0:
                fresh = ans[0]
            elif row[p + 1:q + 1] == ans[:n]:
                return ans[n]
        return fresh

    def _force(self, logits: torch.Tensor, idx: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
        if idx.numel() == 0:
            return logits
        logits = logits.clone()
        rows = logits[idx]
        tgt = rows.gather(1, tok[:, None]).squeeze(1)
        new = torch.maximum(tgt, rows.max(dim=-1).values + self.margin)
        logits[idx, tok] = new.to(logits.dtype)
        self.stats["emits"] += int(idx.numel())
        return logits

    # ------------------------------------------------------------------ full-sequence path (forward / scoring / BPB)
    def begin_full(self, tokens: torch.Tensor, hidden: torch.Tensor):
        rows_l, pos_l, tok_l = [], [], []
        T = tokens.shape[1]
        if self.first:
            tl = tokens.tolist()
            for b, row in enumerate(tl):
                fires = self._fires_row(row, hidden[b], range(0, T))
                if not fires:
                    continue
                for q in range(fires[0][0], T):
                    t = self._emit(row, fires, q)
                    if t is not None:
                        rows_l.append(b); pos_l.append(q); tok_l.append(t)
        self._boost = (torch.tensor(rows_l, dtype=torch.long), torch.tensor(pos_l, dtype=torch.long),
                       torch.tensor(tok_l, dtype=torch.long))

    def apply_slice(self, logits: torch.Tensor, bsz: int, t0: int, t1: int) -> torch.Tensor:
        if self._boost is None or self._boost[0].numel() == 0:
            return logits
        r, p, t = self._boost
        m = (p >= t0) & (p < t1)
        if not bool(m.any()):
            return logits
        idx = (r[m] * (t1 - t0) + (p[m] - t0)).to(logits.device)
        return self._force(logits, idx, t[m].to(logits.device))

    # ------------------------------------------------------------------ KV-cached generation path
    def prefill(self, tokens: torch.Tensor, hidden: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        T = tokens.shape[1]
        tl = tokens.tolist()
        self._hist = []
        idx, tok = [], []
        for b, row in enumerate(tl):
            fires = self._fires_row(row, hidden[b], range(0, T)) if self.first else []
            self._hist.append([f for f in fires if f[0] >= T - 1 - self.max_ans])
            t = self._emit(row, fires, T - 1) if fires else None
            if t is not None:
                idx.append(b); tok.append(t)
        return self._force(logits, torch.tensor(idx, device=logits.device, dtype=torch.long),
                           torch.tensor(tok, device=logits.device, dtype=torch.long))

    def decode(self, tokens: torch.Tensor, h_last: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if self._hist is None or len(self._hist) != tokens.shape[0]:
            return logits
        T = tokens.shape[1]
        q = T - 1
        tl = tokens.tolist()
        idx, tok = [], []
        for b, row in enumerate(tl):
            if self.first:
                self._hist[b] += self._fires_row(row, h_last[b:b + 1], range(q, q + 1))
            self._hist[b] = [f for f in self._hist[b] if f[0] >= q - self.max_ans]
            t = self._emit(row, self._hist[b], q) if self._hist[b] else None
            if t is not None:
                idx.append(b); tok.append(t)
        return self._force(logits, torch.tensor(idx, device=logits.device, dtype=torch.long),
                           torch.tensor(tok, device=logits.device, dtype=torch.long))
