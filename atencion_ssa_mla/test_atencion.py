"""Tests de SSA y MLA con el modelo chico (4 capas, dim 256).

Se puede correr con pytest o directo:

    python -m atencion_ssa_mla.test_atencion
"""

import torch

from .mla import AtencionMLA
from .modelo import D_MODEL_TEST, N_CAPAS_TEST, ModeloTest
from .ssa import AtencionSSA, mascara_ssa

torch.manual_seed(0)


# ------------------------------------------------------------------ SSA

def test_ssa_formas_y_cache():
    attn = AtencionSSA(d_model=256, n_cabezas=8, ventana=8, globales=2)
    x = torch.randn(2, 32, 256)
    salida, (k, v) = attn(x)
    assert salida.shape == (2, 32, 256)
    assert k.shape == (2, 8, 32, 32)
    assert v.shape == (2, 8, 32, 32)


def test_ssa_mascara_ventana_y_globales():
    T, ventana, globales = 20, 4, 2
    m = mascara_ssa(T, ventana, globales)
    assert m.shape == (T, T)
    # Causal: nunca ve el futuro.
    for i in range(T):
        assert not m[i, i + 1:].any()
    # Token normal en 10: globales 0,1 + ventana 7..10.
    assert set(m[10].nonzero().flatten().tolist()) == {0, 1, 7, 8, 9, 10}
    # Token global 1: ve todo el pasado 0..1.
    assert set(m[1].nonzero().flatten().tolist()) == {0, 1}
    # Token normal 15: globales 0,1 + ventana 12..15.
    assert set(m[15].nonzero().flatten().tolist()) == {0, 1, 12, 13, 14, 15}


def test_ssa_causalidad():
    attn = AtencionSSA(d_model=256, n_cabezas=8, ventana=8, globales=2)
    x = torch.randn(1, 16, 256)
    corte = 8
    x2 = x.clone()
    x2[:, corte:] = torch.randn_like(x2[:, corte:])
    a = attn(x)[0]
    b = attn(x2)[0]
    assert torch.allclose(a[:, :corte], b[:, :corte], atol=1e-6)


def test_ssa_cache_equivale_a_completo():
    attn = AtencionSSA(d_model=256, n_cabezas=8, ventana=8, globales=2)
    x = torch.randn(1, 24, 256)
    completo = attn(x)[0]
    mitad = 12
    _, cache = attn(x[:, :mitad])
    segunda = attn(x[:, mitad:], cache)[0]
    assert torch.allclose(completo[:, mitad:], segunda, atol=1e-5)


# ------------------------------------------------------------------ MLA

def test_mla_formas_y_cache():
    attn = AtencionMLA(d_model=256, n_cabezas=8, d_cabeza=32,
                       d_latente=128, d_rope=16)
    x = torch.randn(2, 32, 256)
    salida, (c_kv, k_rope) = attn(x)
    assert salida.shape == (2, 32, 256)
    assert c_kv.shape == (2, 32, 128)
    assert k_rope.shape == (2, 32, 16)


def test_mla_cache_menor_que_mha():
    attn = AtencionMLA(d_model=256, n_cabezas=8, d_cabeza=32,
                       d_latente=128, d_rope=16)
    mha_por_token = 2 * attn.n_cabezas * attn.d_cabeza  # K y V por cabeza
    assert attn.tamano_cache_por_token() == 128 + 16
    assert attn.tamano_cache_por_token() < mha_por_token


def test_mla_causalidad():
    attn = AtencionMLA(d_model=256, n_cabezas=8, d_cabeza=32,
                       d_latente=128, d_rope=16)
    x = torch.randn(1, 16, 256)
    corte = 8
    x2 = x.clone()
    x2[:, corte:] = torch.randn_like(x2[:, corte:])
    a = attn(x)[0]
    b = attn(x2)[0]
    assert torch.allclose(a[:, :corte], b[:, :corte], atol=1e-6)


def test_mla_cache_equivale_a_completo():
    attn = AtencionMLA(d_model=256, n_cabezas=8, d_cabeza=32,
                       d_latente=128, d_rope=16)
    x = torch.randn(1, 24, 256)
    completo = attn(x)[0]
    mitad = 12
    _, cache = attn(x[:, :mitad])
    segunda = attn(x[:, mitad:], cache)[0]
    assert torch.allclose(completo[:, mitad:], segunda, atol=1e-5)


# ---------------------------------------------------------------- modelo

def test_modelo_4_capas_dim_256():
    for tipo in ("ssa", "mla"):
        modelo = ModeloTest(tipo=tipo, vocab=128)
        assert len(modelo.bloques) == N_CAPAS_TEST == 4
        assert modelo.d_model == D_MODEL_TEST == 256
        idx = torch.randint(0, 128, (2, 16))
        logits, caches = modelo(idx)
        assert logits.shape == (2, 16, 128)
        assert len(caches) == 4
        perdida = logits.float().pow(2).mean()
        perdida.backward()
        assert modelo.embed.weight.grad is not None


def test_modelo_cache_equivale_a_completo():
    for tipo in ("ssa", "mla"):
        modelo = ModeloTest(tipo=tipo, vocab=128)
        idx = torch.randint(0, 128, (1, 16))
        completo, _ = modelo(idx)
        mitad = 8
        _, caches = modelo(idx[:, :mitad])
        segunda, _ = modelo(idx[:, mitad:], caches)
        assert torch.allclose(completo[:, mitad:], segunda, atol=1e-4)


def main():
    pruebas = [v for k, v in sorted(globals().items())
               if k.startswith("test_") and callable(v)]
    for prueba in pruebas:
        prueba()
        print(f"OK  {prueba.__name__}")
    print(f"{len(pruebas)} tests OK")


if __name__ == "__main__":
    main()
