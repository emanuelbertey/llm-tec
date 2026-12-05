"""Modelo chico para probar 4 atenciones: 4 capas, dim 256."""

import torch
import torch.nn as nn

from .mla import AtencionMLA
from .moba import AtencionMoBA
from .ssa import AtencionSSA
from .ssa_router import AtencionSSARouter

N_CAPAS_TEST = 4
D_MODEL_TEST = 256
TIPOS = ("ssa", "ssa_router", "moba", "mla")


class Bloque(nn.Module):
    """Pre-norm: atención (uno de los 4 tipos) + MLP."""

    def __init__(self, tipo="mla", d_model=D_MODEL_TEST, n_cabezas=8,
                 ventana=64, globales=4, attn_kwargs=None):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        kw = attn_kwargs or {}
        if tipo == "ssa":
            self.attn = AtencionSSA(
                d_model, n_cabezas, ventana=ventana, globales=globales
            )
        elif tipo == "ssa_router":
            self.attn = AtencionSSARouter(
                d_model, n_cabezas, ventana=ventana, globales=globales, **kw
            )
        elif tipo == "moba":
            self.attn = AtencionMoBA(
                d_model, n_cabezas, globales=globales
            )
        elif tipo == "mla":
            self.attn = AtencionMLA(d_model, n_cabezas)
        else:
            raise ValueError(f"tipo de atención desconocido: {tipo}")
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x, cache=None):
        h, cache = self.attn(self.norm1(x), cache)
        x = x + h
        return x + self.mlp(self.norm2(x)), cache


class ModeloTest(nn.Module):
    """Transformer mínimo: 4 capas y dim 256 por defecto."""

    def __init__(self, tipo="mla", vocab=128, n_capas=N_CAPAS_TEST,
                 d_model=D_MODEL_TEST, n_cabezas=8, max_pos=512,
                 attn_kwargs=None):
        super().__init__()
        self.tipo = tipo
        self.n_capas = n_capas
        self.d_model = d_model
        self.embed = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(max_pos, d_model)
        self.bloques = nn.ModuleList(
            [Bloque(tipo, d_model, n_cabezas, attn_kwargs=attn_kwargs)
             for _ in range(n_capas)]
        )
        self.norm_final = nn.LayerNorm(d_model)
        self.cabeza = nn.Linear(d_model, vocab, bias=False)

    def forward(self, idx, caches=None):
        """idx (B, T) de ids; caches = lista opcional por capa."""
        B, T = idx.shape
        offset = 0
        if caches is not None and caches[0] is not None:
            # SSA guarda k (B, H, T, dh) y MLA c_kv (B, T, latente).
            c0 = caches[0][0]
            offset = c0.shape[1] if c0.dim() == 3 else c0.shape[2]
        pos = torch.arange(offset, offset + T, device=idx.device)
        x = self.embed(idx) + self.pos(pos)[None]
        nuevos = []
        for i, bloque in enumerate(self.bloques):
            entrada = None if caches is None else caches[i]
            x, c = bloque(x, entrada)
            nuevos.append(c)
        return self.cabeza(self.norm_final(x)), nuevos

    def perdida_aux(self):
        """Suma de las pérdidas auxiliares de router (None si no hay).

        Entrenar con ``loss_lm + modelo.perdida_aux()``: es lo que da
        gradiente a las proyecciones del router (el top-k no lo hace).
        """
        aux = [b.attn.aux for b in self.bloques
               if isinstance(getattr(b.attn, "aux", None), torch.Tensor)]
        if not aux:
            return None
        return sum(aux)
