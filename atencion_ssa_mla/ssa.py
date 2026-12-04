"""SSA: Sparse Self-Attention (ventana local + tokens globales).

Variante causal y simple de atención dispersa:

- cada token atiende a los ``ventana`` tokens anteriores (incluido él);
- los primeros ``globales`` tokens son "globales": todos los ven;
- los globales también ven todo el pasado (siempre causal).

La máscara es booleana (``True`` = permitido) y se usa con
``F.scaled_dot_product_attention``. Sin kernels propios: es para tests.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def mascara_ssa(T, ventana=64, globales=4, offset=0, dispositivo=None):
    """Máscara (T, offset + T) de consultas nuevas contra todas las claves.

    ``offset`` = cuántos tokens ya están en la caché. La fila i es la
    consulta absoluta ``offset + i`` y la columna j la clave ``j``.
    """
    q = torch.arange(offset, offset + T, device=dispositivo)
    k = torch.arange(offset + T, device=dispositivo)
    causal = k[None, :] <= q[:, None]
    cerca = k[None, :] > (q[:, None] - ventana)
    fila_global = q[:, None] < globales
    col_global = k[None, :] < globales
    return causal & (cerca | fila_global | col_global)


class AtencionSSA(nn.Module):
    """Multi-cabeza causal con ventana local y tokens globales."""

    def __init__(self, d_model=256, n_cabezas=8, ventana=64, globales=4):
        super().__init__()
        assert d_model % n_cabezas == 0, "d_model debe dividir a n_cabezas"
        self.n_cabezas = n_cabezas
        self.d_cabeza = d_model // n_cabezas
        self.ventana = ventana
        self.globales = globales
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, cache=None):
        """x (B, T, D); cache = (k, v) de tokens anteriores o None.

        Devuelve (salida, cache_nuevo) con cache_nuevo = (k, v) completos.
        """
        B, T, D = x.shape
        H, dh = self.n_cabezas, self.d_cabeza
        # k de la caché es (B, H, T, dh): los tokens van en dim 2.
        offset = 0 if cache is None else cache[0].shape[2]

        q = self.w_q(x).view(B, T, H, dh).transpose(1, 2)
        k = self.w_k(x).view(B, T, H, dh).transpose(1, 2)
        v = self.w_v(x).view(B, T, H, dh).transpose(1, 2)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)

        mask = mascara_ssa(
            T, self.ventana, self.globales, offset=offset, dispositivo=x.device
        )
        salida = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        salida = salida.transpose(1, 2).reshape(B, T, D)
        return self.w_o(salida), (k, v)
