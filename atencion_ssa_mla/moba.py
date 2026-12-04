"""MoBA/NSA: atención dispersa por bloques con top-k.

- Se parte la secuencia en bloques de ``tam_bloque`` tokens.
- Cada bloque se representa con la media de sus K.
- Cada consulta puntúa ``q · media(K_bloque)`` y elige los top-k bloques
  ANTERIORES (nunca el actual por ruteo: el bloque actual siempre se
  atiende completo, como la ventana deslizante de NSA).
- Atención exacta solo sobre los tokens de esos bloques + el bloque
  actual + los primeros ``globales`` tokens.

A diferencia de SSA con router, acá no hay router aparte: el puntaje de
bloque usa las mismas Q/K de la atención (MoBA).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .comun import (
    mascara_desde_bloques,
    promedio_bloques,
    topk_con_permitidos,
)


class AtencionMoBA(nn.Module):
    def __init__(self, d_model=256, n_cabezas=8, tam_bloque=16,
                 top_bloques=4, globales=4):
        super().__init__()
        assert d_model % n_cabezas == 0, "d_model debe dividir a n_cabezas"
        self.n_cabezas = n_cabezas
        self.d_cabeza = d_model // n_cabezas
        self.tam_bloque = tam_bloque
        self.top_bloques = top_bloques
        self.globales = globales
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, cache=None, devuelve_mascara=False):
        """x (B, T, D); cache = (k, v) o None."""
        B, T, D = x.shape
        H, dh = self.n_cabezas, self.d_cabeza
        s = self.tam_bloque
        # k de la caché es (B, H, T, dh): los tokens van en dim 2.
        offset = 0 if cache is None else cache[0].shape[2]

        q = self.w_q(x).view(B, T, H, dh).transpose(1, 2)
        k = self.w_k(x).view(B, T, H, dh).transpose(1, 2)
        v = self.w_v(x).view(B, T, H, dh).transpose(1, 2)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        nuevo_cache = (k, v)
        Tall = k.shape[2]

        # Puntaje consulta-bloque con las mismas Q/K (MoBA).
        reps = promedio_bloques(k, s)                    # (B, H, nb, dh)
        punt = torch.einsum("bhtd,bhnd->bhtn", q, reps) * (dh ** -0.5)

        idx_q = torch.arange(offset, offset + T, device=x.device)
        idx_k = torch.arange(Tall, device=x.device)
        inicio_b = torch.arange(reps.shape[2], device=x.device) * s
        # Solo bloques ya terminados: el bloque actual va por la ventana.
        perm = (inicio_b + s)[None, :] <= idx_q[:, None]  # (T, nb)
        sel = topk_con_permitidos(punt, self.top_bloques, perm)

        m = mascara_desde_bloques(sel, s, Tall)           # (B, H, T, Tall)
        # Bloque actual (ventana deslizante) + globales, siempre causal.
        actual = (idx_k // s)[None, :] == (idx_q // s)[:, None]
        m = m | actual[None, None]
        m = m | (idx_k < self.globales)[None, None, None, :]
        m = m & (idx_k[None, :] <= idx_q[:, None])[None, None]

        salida = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        salida = salida.transpose(1, 2).reshape(B, T, D)
        out = self.w_o(salida)
        if devuelve_mascara:
            return out, nuevo_cache, m
        return out, nuevo_cache
