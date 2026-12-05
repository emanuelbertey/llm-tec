"""Compara variantes del router de SSA entrenando cada una y midiendo.

Variantes:
- balanceo: solo la auxiliar de reparto (como estaba).
- +destilacion: aprende a imitar q·media(K) de la atención (el LM entrena
  esas Q/K).
- +peso suave: straight-through; la atención pesa los bloques elegidos
  con pesos diferenciables, así el gradiente del LM llega al router.
- +dest+suave: ambas señales juntas.
- compartido: router con las Q/K de la atención (estilo MoBA).

Uso:

    python -m atencion_ssa_mla.probar_router
"""

import time

import torch
import torch.nn.functional as F

from .modelo import ModeloTest
from .test_wiki import _eval_router, cargar_texto, tokenizar

PASOS = 60
T = 256
B = 2

VARIANTES = [
    ("balanceo", {"coef_imp": 0.0}),
    ("+destilacion", {"coef_imp": 0.01}),
    ("+peso suave", {"coef_imp": 0.0, "peso_suave": True}),
    ("+dest+suave", {"coef_imp": 0.01, "peso_suave": True}),
    ("compartido", {"coef_imp": 0.0, "router_compartido": True}),
]


def entrenar(tokens, vocab, kw, pasos=PASOS):
    torch.manual_seed(0)
    modelo = ModeloTest(tipo="ssa_router", vocab=vocab, attn_kwargs=kw)
    datos = torch.tensor(tokens)
    idx_eval = datos[1000:1000 + T][None]
    grupos = {}
    for n, p in modelo.named_parameters():
        if n.endswith(("w_qr.weight", "w_kr.weight")):
            grupos.setdefault("router", []).append(p)
        else:
            grupos.setdefault("resto", []).append(p)
    opt = torch.optim.AdamW([
        {"params": g, "lr": 1e-3 if k == "router" else 1e-4}
        for k, g in grupos.items()
    ])
    t0 = time.perf_counter()
    lm = aux = None
    for _ in range(pasos):
        i = torch.randint(0, len(datos) - T - 1, (B,))
        idx = torch.stack([datos[j:j + T + 1] for j in i])
        logits, _ = modelo(idx[:, :-1])
        lm = F.cross_entropy(logits.reshape(-1, vocab), idx[:, 1:].reshape(-1))
        aux = modelo.perdida_aux()
        opt.zero_grad(set_to_none=True)
        (lm + aux).backward()
        opt.step()
    seg = time.perf_counter() - t0
    pct, prec, acierto = _eval_router(modelo, idx_eval)
    return {
        "lm": float(lm.detach()), "aux": float(aux.detach()),
        "pct": pct, "precision": prec, "acierto": acierto,
        "seg": seg,
    }


def main():
    tokens, vocab, nombre_tok = tokenizar(cargar_texto())
    print(f"tokenizer: {nombre_tok} | T={T} | pasos={PASOS}\n")
    print(f"{'variante':14s} | {'lm':>6s} | {'aux':>6s} | "
          f"{'% ctx':>6s} | {'prec':>6s} | {'acierto':>7s} | {'s':>5s}")
    print("-" * 72)
    for nombre, kw in VARIANTES:
        r = entrenar(tokens, vocab, kw)
        print(f"{nombre:14s} | {r['lm']:6.3f} | {r['aux']:6.4f} | "
              f"{r['pct']:5.1f}% | {r['precision']:6.3f} | "
              f"{r['acierto']:7.3f} | {r['seg']:5.1f}")


if __name__ == "__main__":
    main()
