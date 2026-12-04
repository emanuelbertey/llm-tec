"""Utilidades compartidas por las atenciones dispersas por bloques."""

import torch
import torch.nn.functional as F


def promedio_bloques(t, tam_bloque):
    """t (..., T, d) -> (..., n_bloques, d) con la media por bloque."""
    T = t.shape[-2]
    n_bloques = (T + tam_bloque - 1) // tam_bloque
    falta = n_bloques * tam_bloque - T
    if falta:
        t = F.pad(t, (0, 0, 0, falta))
    lote = t.shape[:-2]
    t = t.reshape(*lote, n_bloques, tam_bloque, t.shape[-1])
    return t.mean(dim=-2)


def mascara_desde_bloques(sel, tam_bloque, Tall):
    """sel (..., T, n_bloques) bool -> máscara de tokens (..., T, Tall)."""
    *lote, T, n_bloques = sel.shape
    m = sel.unsqueeze(-1).expand(*lote, T, n_bloques, tam_bloque)
    m = m.reshape(*lote, T, n_bloques * tam_bloque)
    return m[..., :Tall]


def topk_con_permitidos(puntajes, k, permitidos):
    """Top-k respetando la máscara: devuelve selección bool (..., N)."""
    puntajes = puntajes.masked_fill(~permitidos, float("-inf"))
    k = min(k, puntajes.shape[-1])
    idx = puntajes.topk(k, dim=-1).indices
    sel = torch.zeros_like(puntajes, dtype=torch.bool)
    sel.scatter_(-1, idx, True)
    return sel & permitidos


def mascara_local_y_globales(idx_q, idx_k, ventana, globales):
    """Ventana causal local + tokens globales, (T, Tall) bool."""
    causal = idx_k[None, :] <= idx_q[:, None]
    cerca = idx_k[None, :] > (idx_q[:, None] - ventana)
    global_col = (idx_k < globales)[None, :]
    return causal & (cerca | global_col)
