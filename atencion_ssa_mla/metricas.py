"""Métricas de las 4 atenciones (dim 256).

Uso:

    python -m atencion_ssa_mla.metricas

Mide por tipo: parámetros, caché por token, tokens atendidos por consulta
(media y % del contexto) y tiempo de forward. Para el router y MoBA
muestra además cuántos bloques distintos se usan.
"""

import time

import torch

from .mla import AtencionMLA
from .moba import AtencionMoBA
from .modelo import TIPOS
from .ssa import AtencionSSA, mascara_ssa
from .ssa_router import AtencionSSARouter

D_MODEL = 256
N_CABEZAS = 8
T = 256


def _attn(tipo):
    if tipo == "ssa":
        return AtencionSSA(D_MODEL, N_CABEZAS, ventana=16, globales=4)
    if tipo == "ssa_router":
        return AtencionSSARouter(D_MODEL, N_CABEZAS, ventana=16, globales=4)
    if tipo == "moba":
        return AtencionMoBA(D_MODEL, N_CABEZAS, globales=4)
    return AtencionMLA(D_MODEL, N_CABEZAS, d_cabeza=32,
                       d_latente=128, d_rope=16)


def metricas(tipo, T=T, reps=20):
    torch.manual_seed(0)
    attn = _attn(tipo)
    x = torch.randn(1, T, D_MODEL)
    with torch.no_grad():
        if tipo in ("ssa_router", "moba"):
            _, cache, m = attn(x, devuelve_mascara=True)
            vistos = m.float().mean(1) if m.dim() == 4 else m.float()
            vistos = vistos[0]  # (T, Tall)
            bloques_usados = None
            if tipo == "ssa_router":
                sel = attn.ultima_seleccion if hasattr(attn, "ultima_seleccion") else None
                if sel is not None:
                    bloques_usados = int(sel.any(dim=(0, 1)).sum())
        elif tipo == "ssa":
            m = mascara_ssa(T, attn.ventana, attn.globales)
            vistos = m.float()
            bloques_usados = None
        else:
            vistos = torch.tril(torch.ones(T, T))
            bloques_usados = None

        pos = torch.arange(1, T + 1)
        media = float(vistos.sum(-1).div(pos).mean())
        pct = 100.0 * float(vistos.sum()) / float(pos.sum())

        for _ in range(3):
            attn(x)
        t0 = time.perf_counter()
        for _ in range(reps):
            attn(x)
        ms = 1000.0 * (time.perf_counter() - t0) / reps

    if tipo == "mla":
        cache_token = attn.tamano_cache_por_token()
    else:
        cache_token = 2 * N_CABEZAS * attn.d_cabeza
        if tipo == "ssa_router":
            cache_token += attn.d_router
    return {
        "tipo": tipo,
        "params": sum(p.numel() for p in attn.parameters()),
        "cache_por_token": cache_token,
        "vistos_media": round(media, 1),
        "pct_contexto": round(pct, 1),
        "bloques_usados": bloques_usados,
        "ms_forward": round(ms, 2),
    }


def main():
    filas = [metricas(t) for t in TIPOS]
    ancho = 13
    cab = ("tipo", "params", "cache/tok", "vistos/consulta", "% contexto",
           "bloques", "ms")
    print(" | ".join(c.ljust(ancho) for c in cab))
    print("-" * (ancho * len(cab) + 3 * (len(cab) - 1)))
    for f in filas:
        vals = (f["tipo"], f"{f['params']:,}", f["cache_por_token"],
                f["vistos_media"], f"{f['pct_contexto']}%",
                f["bloques_usados"] if f["bloques_usados"] is not None else "-",
                f["ms_forward"])
        print(" | ".join(str(v).ljust(ancho) for v in vals))


if __name__ == "__main__":
    main()
