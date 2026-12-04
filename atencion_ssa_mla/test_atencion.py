"""Tests de las 4 atenciones con el modelo chico (4 capas, dim 256).

Tipos: ``ssa`` (ventana), ``ssa_router`` (router jerárquico estilo SubQ),
``moba`` (bloques top-k estilo MoBA/NSA) y ``mla`` (latente).

Se puede correr con pytest o directo:

    python -m atencion_ssa_mla.test_atencion
"""

import torch

from .mla import AtencionMLA
from .moba import AtencionMoBA
from .modelo import D_MODEL_TEST, N_CAPAS_TEST, TIPOS, ModeloTest
from .ssa import AtencionSSA, mascara_ssa
from .ssa_router import AtencionSSARouter

torch.manual_seed(0)


def _attn(tipo):
    if tipo == "ssa":
        return AtencionSSA(256, 8, ventana=8, globales=2)
    if tipo == "ssa_router":
        return AtencionSSARouter(256, 8, ventana=8, globales=2)
    if tipo == "moba":
        return AtencionMoBA(256, 8, globales=2)
    return AtencionMLA(256, 8, d_cabeza=32, d_latente=128, d_rope=16)


def test_hay_4_tipos():
    assert TIPOS == ("ssa", "ssa_router", "moba", "mla")


# --------------------------------------------------- comunes a las 4

def test_formas():
    for tipo in TIPOS:
        x = torch.randn(2, 32, 256)
        salida, cache = _attn(tipo)(x)
        assert salida.shape == (2, 32, 256), tipo
        assert isinstance(cache, tuple), tipo


def test_causalidad():
    for tipo in TIPOS:
        attn = _attn(tipo)
        x = torch.randn(1, 16, 256)
        corte = 8
        x2 = x.clone()
        x2[:, corte:] = torch.randn_like(x2[:, corte:])
        a = attn(x)[0]
        b = attn(x2)[0]
        assert torch.allclose(a[:, :corte], b[:, :corte], atol=1e-6), tipo


def test_cache_equivale_a_completo():
    for tipo in TIPOS:
        attn = _attn(tipo)
        x = torch.randn(1, 24, 256)
        completo = attn(x)[0]
        mitad = 12
        _, cache = attn(x[:, :mitad])
        segunda = attn(x[:, mitad:], cache)[0]
        assert torch.allclose(completo[:, mitad:], segunda, atol=1e-5), tipo


# ------------------------------------------------------------------ SSA

def test_ssa_mascara_ventana_y_globales():
    T, ventana, globales = 20, 4, 2
    m = mascara_ssa(T, ventana, globales)
    assert m.shape == (T, T)
    for i in range(T):
        assert not m[i, i + 1:].any()
    assert set(m[10].nonzero().flatten().tolist()) == {0, 1, 7, 8, 9, 10}
    assert set(m[1].nonzero().flatten().tolist()) == {0, 1}
    assert set(m[15].nonzero().flatten().tolist()) == {0, 1, 12, 13, 14, 15}


# --------------------------------------------------------- SSA router

def test_router_aux_entrena_router():
    """El top-k no da gradiente: la pérdida auxiliar sí entrena w_qr/w_kr."""
    modelo = ModeloTest(tipo="ssa_router", vocab=128)
    idx = torch.randint(0, 128, (2, 16))
    logits, _ = modelo(idx)
    aux = modelo.perdida_aux()
    assert aux is not None and aux.requires_grad
    (logits.float().pow(2).mean() + aux).backward()
    attn = modelo.bloques[0].attn
    assert attn.w_qr.weight.grad is not None
    assert attn.w_kr.weight.grad is not None


def test_solo_router_tiene_aux():
    for tipo in ("ssa", "moba", "mla"):
        modelo = ModeloTest(tipo=tipo, vocab=128)
        modelo(torch.randint(0, 128, (1, 16)))
        assert modelo.perdida_aux() is None, tipo


def test_router_dispersion_y_limites():
    attn = AtencionSSARouter(256, 8, ventana=8, globales=2)
    x = torch.randn(1, 64, 256)
    _, cache, m = attn(x, devuelve_mascara=True)
    assert m.shape == (1, 64, 64)
    assert cache[0].shape == (1, 8, 64, 32)
    # Causal estricto.
    assert not m[0].triu(1).any()
    # Tope de tokens vistos: clusters + ventana + globales.
    tope = (attn.top_clusters * attn.bloques_por_cluster * attn.tam_bloque
            + attn.ventana + attn.globales)
    assert int(m.sum(-1).max()) <= tope
    # La ventana local y los globales nunca se pierden.
    assert m[0, -1, -1]
    assert m[0, -1, 0]


# ---------------------------------------------------------- MoBA/NSA

def test_moba_dispersion_y_limites():
    attn = AtencionMoBA(256, 8, globales=2)
    x = torch.randn(1, 64, 256)
    _, _, m = attn(x, devuelve_mascara=True)
    assert m.shape == (1, 8, 64, 64)
    assert not m[0, 0].triu(1).any()
    tope = (attn.top_bloques * attn.tam_bloque + attn.tam_bloque
            + attn.globales)
    assert int(m.sum(-1).max()) <= tope
    # El bloque actual siempre está: el token se ve a sí mismo.
    assert m[0, 0, -1, -1]


# ------------------------------------------------------------------ MLA

def test_mla_cache_menor_que_mha():
    attn = AtencionMLA(256, 8, d_cabeza=32, d_latente=128, d_rope=16)
    mha_por_token = 2 * attn.n_cabezas * attn.d_cabeza
    assert attn.tamano_cache_por_token() == 128 + 16
    assert attn.tamano_cache_por_token() < mha_por_token


# ---------------------------------------------------------------- modelo

def test_modelo_4_capas_dim_256():
    for tipo in TIPOS:
        modelo = ModeloTest(tipo=tipo, vocab=128)
        assert len(modelo.bloques) == N_CAPAS_TEST == 4
        assert modelo.d_model == D_MODEL_TEST == 256
        idx = torch.randint(0, 128, (2, 16))
        logits, caches = modelo(idx)
        assert logits.shape == (2, 16, 128), tipo
        assert len(caches) == 4
        logits.float().pow(2).mean().backward()
        assert modelo.embed.weight.grad is not None, tipo


def test_modelo_cache_equivale_a_completo():
    for tipo in TIPOS:
        modelo = ModeloTest(tipo=tipo, vocab=128)
        idx = torch.randint(0, 128, (1, 16))
        completo, _ = modelo(idx)
        mitad = 8
        _, caches = modelo(idx[:, :mitad])
        segunda, _ = modelo(idx[:, mitad:], caches)
        assert torch.allclose(completo[:, mitad:], segunda, atol=1e-4), tipo


def main():
    pruebas = [v for k, v in sorted(globals().items())
               if k.startswith("test_") and callable(v)]
    for prueba in pruebas:
        prueba()
        print(f"OK  {prueba.__name__}")
    print(f"{len(pruebas)} tests OK")


if __name__ == "__main__":
    main()
