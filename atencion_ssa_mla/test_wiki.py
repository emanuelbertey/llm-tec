"""Test con Wikipedia real: diferencia de atención entre variantes y velocidad.

Descarga ~16 KB de wikitexto de es.wikipedia (y lo cachea en
``wiki_16kb.txt``), tokeniza con el tokenizer HuggingFace ``bpe32k`` del
repo (o bytes UTF-8 si ``tokenizers`` no está instalado) y mide para las
4 atenciones:

- tokens vistos por consulta y % del contexto;
- solapamiento (Jaccard) entre las máscaras de las variantes dispersas;
- diferencia de salida relativa con las MISMAS proyecciones Q/K/V/O;
- velocidad (ms por forward) y caché por token.

Uso:

    python -m atencion_ssa_mla.test_wiki
"""

import time
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mla import AtencionMLA
from .moba import AtencionMoBA
from .modelo import ModeloTest
from .ssa import AtencionSSA, mascara_ssa
from .ssa_router import AtencionSSARouter

URL_WIKI = ("https://es.wikipedia.org/w/index.php?"
            "title=Aprendizaje_autom%C3%A1tico&action=raw")
CHARS_WIKI = 16000
D_MODEL = 256
N_CABEZAS = 8
T = 1024
REPS = 10


def cargar_texto(cache=None):
    """Wikitexto de Wikipedia (~16 KB), cacheado en disco."""
    cache = cache or Path(__file__).with_name("wiki_16kb.txt")
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    pedido = urllib.request.Request(
        URL_WIKI, headers={"User-Agent": "atencion-ssa-mla-test/1.0"}
    )
    with urllib.request.urlopen(pedido, timeout=30) as r:
        texto = r.read().decode("utf-8")
    texto = texto[:CHARS_WIKI]
    cache.write_text(texto, encoding="utf-8")
    return texto


def tokenizar(texto):
    """HF bpe32k si está disponible; si no, bytes UTF-8."""
    ruta = (Path(__file__).parents[1] / "wtable-lm" / "assets"
            / "bpe32k.json")
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(ruta))
        return tok.encode(texto).ids, tok.get_vocab_size(), "bpe32k HF"
    except Exception:
        return list(texto.encode("utf-8")), 256, "bytes UTF-8"


def _attn(tipo):
    if tipo == "ssa":
        return AtencionSSA(D_MODEL, N_CABEZAS, ventana=16, globales=4)
    if tipo == "ssa_router":
        return AtencionSSARouter(D_MODEL, N_CABEZAS, ventana=16, globales=4)
    if tipo == "moba":
        return AtencionMoBA(D_MODEL, N_CABEZAS, globales=4)
    return AtencionMLA(D_MODEL, N_CABEZAS, d_cabeza=32,
                       d_latente=128, d_rope=16)


def _mascara(tipo, attn, x):
    """Máscara (cabezas, T, T) de tokens que ve cada consulta."""
    with torch.no_grad():
        if tipo == "ssa_router":
            return attn(x, devuelve_mascara=True)[2][0][None]
        if tipo == "moba":
            return attn(x, devuelve_mascara=True)[2][0]
        if tipo == "ssa":
            return mascara_ssa(T, attn.ventana, attn.globales)[None]
        return torch.tril(torch.ones(T, T, dtype=torch.bool))[None]


def _jaccard(a, b):
    """Jaccard promedio por par de cabezas (las de 1 cabeza se repiten)."""
    h = max(a.shape[0], b.shape[0])
    if a.shape[0] == 1:
        a = a.expand(h, -1, -1)
    if b.shape[0] == 1:
        b = b.expand(h, -1, -1)
    interseccion = (a & b).sum(-1).float()
    union = (a | b).sum(-1).float().clamp(min=1)
    return float((interseccion / union).mean())


def medir(tokens, vocab):
    torch.manual_seed(0)
    emb = nn.Embedding(vocab, D_MODEL)
    idx = torch.tensor(tokens[:T])[None]
    x = emb(idx)

    filas = {}
    salidas = {}
    mascaras = {}
    for tipo in ("ssa", "ssa_router", "moba", "mla"):
        attn = _attn(tipo)
        mask = _mascara(tipo, attn, x)
        pos = torch.arange(1, T + 1)
        # Media por cabeza (no unión): cada cabeza elige sus propios bloques.
        vistos = float(mask.float().sum(-1).div(pos).mean())
        pct = (100.0 * float(mask.float().sum())
               / (float(pos.sum()) * mask.shape[0]))
        with torch.no_grad():
            for _ in range(2):
                attn(x)
            t0 = time.perf_counter()
            for _ in range(REPS):
                salida = attn(x)[0]
            ms = 1000.0 * (time.perf_counter() - t0) / REPS
        salidas[tipo] = salida
        mascaras[tipo] = mask
        filas[tipo] = {
            "params": sum(p.numel() for p in attn.parameters()),
            "cache": (attn.tamano_cache_por_token() if tipo == "mla"
                      else 2 * N_CABEZAS * attn.d_cabeza
                      + (attn.d_router if tipo == "ssa_router" else 0)),
            "vistos": vistos,
            "pct": pct,
            "ms": ms,
        }

    # Misma inicialización de Q/K/V/O para comparar salidas entre las 3
    # dispersas (MLA tiene otra estructura de proyecciones).
    ssa = _attn("ssa")
    router = _attn("ssa_router")
    moba = _attn("moba")
    compartidas = {k: v for k, v in ssa.state_dict().items()
                   if k.split(".")[0] in ("w_q", "w_k", "w_v", "w_o")}
    router.load_state_dict(compartidas, strict=False)
    moba.load_state_dict(compartidas, strict=False)
    with torch.no_grad():
        y_ssa = ssa(x)[0]
        y_router = router(x)[0]
        y_moba = moba(x)[0]

    def dif_rel(a, b):
        return float((a - b).norm() / a.norm().clamp(min=1e-8))

    # --- precisión vs atención densa de referencia (mismas Q/K) ---
    # Para cada consulta y cabeza: ¿los tokens elegidos están entre los
    # top-n por peso de atención densa? + masa de atención capturada.
    q = ssa.w_q(x).view(1, T, N_CABEZAS, D_MODEL // N_CABEZAS)
    k = ssa.w_k(x).view(1, T, N_CABEZAS, D_MODEL // N_CABEZAS)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    punt = q @ k.transpose(-1, -2) * (q.shape[-1] ** -0.5)
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
    pesos = torch.softmax(punt.masked_fill(~causal, float("-inf")), dim=-1)[0]
    orden = pesos.argsort(dim=-1, descending=True)
    rango = torch.empty_like(orden)
    rango.scatter_(-1, orden, torch.arange(T).expand_as(orden))

    precision = {}
    masa = {}
    acierto = {}
    sb = 16
    nb = T // sb
    masa_b = pesos.reshape(pesos.shape[0], T, nb, sb).sum(-1)
    top_b = masa_b.argmax(-1)                          # (H, T)
    for tipo, mask in mascaras.items():
        h = mask.shape[0]
        m = mask.expand(pesos.shape[0], -1, -1) if h == 1 else mask
        p = pesos[: m.shape[0]]
        n = m.sum(-1)
        topn = rango[: m.shape[0]] < n[..., None]
        precision[tipo] = float(
            ((m & topn).sum(-1).float() / n.clamp(min=1)).mean())
        masa[tipo] = float((p * m).sum(-1).mean().detach())
        mb = m.reshape(m.shape[0], T, nb, sb).any(-1)
        acierto[tipo] = float(
            mb.gather(-1, top_b[: m.shape[0], :, None]).float().mean())

    return {
        "filas": filas,
        "jaccard": {
            "ssa-router": _jaccard(mascaras["ssa"], mascaras["ssa_router"]),
            "ssa-moba": _jaccard(mascaras["ssa"], mascaras["moba"]),
            "router-moba": _jaccard(mascaras["ssa_router"], mascaras["moba"]),
            "mla-router": _jaccard(mascaras["mla"], mascaras["ssa_router"]),
        },
        "dif_salida": {
            "ssa-router": dif_rel(y_ssa, y_router),
            "ssa-moba": dif_rel(y_ssa, y_moba),
            "router-moba": dif_rel(y_router, y_moba),
        },
        "precision": precision,
        "masa": masa,
        "acierto": acierto,
    }


def _eval_router(modelo, idx):
    """% de contexto atendido y precisión del ruteo (vs densa, mismas Q/K)."""
    modelo.eval()
    with torch.no_grad():
        B, T = idx.shape
        x = modelo.embed(idx) + modelo.pos(torch.arange(T))[None]
        bloque = modelo.bloques[0]
        h = bloque.norm1(x)
        _, _, m = bloque.attn(h, devuelve_mascara=True)
        m = m[0]
        pos = torch.arange(1, T + 1)
        pct = 100.0 * float(m.float().sum()) / float(pos.sum())

        H = bloque.attn.n_cabezas
        dh = bloque.attn.d_cabeza
        q = bloque.attn.w_q(h).view(B, T, H, dh).transpose(1, 2)
        k = bloque.attn.w_k(h).view(B, T, H, dh).transpose(1, 2)
        punt = q @ k.transpose(-1, -2) * (dh ** -0.5)
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
        pesos = torch.softmax(
            punt.masked_fill(~causal, float("-inf")), dim=-1)[0]
        orden = pesos.argsort(dim=-1, descending=True)
        rango = torch.empty_like(orden)
        rango.scatter_(-1, orden, torch.arange(T).expand_as(orden))
        n = m.sum(-1)
        topn = rango < n[None, :, None]
        prec = float(((m[None] & topn).sum(-1).float()
                      / n.clamp(min=1)[None]).mean())
        # Acierto: ¿eligió el bloque con más masa de atención?
        sb = 16
        nb = T // sb
        masa_b = pesos.reshape(H, T, nb, sb).sum(-1)
        top_b = masa_b.argmax(-1)                      # (H, T)
        mb = m.reshape(1, T, nb, sb).expand(H, T, nb, sb).any(-1)
        acierto = float(mb.gather(-1, top_b[..., None]).float().mean())
    modelo.train()
    return pct, prec, acierto


def entrenar_router_rapido(tokens, vocab, pasos=100, T=256, B=2, cada=10):
    """Entrena el router y anota cómo evoluciona cada 10 pasos."""
    torch.manual_seed(0)
    modelo = ModeloTest(tipo="ssa_router", vocab=vocab)
    datos = torch.tensor(tokens)
    router_params = [p for n, p in modelo.named_parameters()
                     if n.endswith(("w_qr.weight", "w_kr.weight"))]
    otros = [p for n, p in modelo.named_parameters()
             if not n.endswith(("w_qr.weight", "w_kr.weight"))]
    opt = torch.optim.AdamW([
        {"params": router_params, "lr": 1e-3},
        {"params": otros, "lr": 1e-4},
    ])
    idx_eval = datos[1000:1000 + T][None]
    historia = []
    grad_router = None
    t0 = time.perf_counter()
    for paso in range(pasos + 1):
        if paso % cada == 0:
            pct, prec, acierto = _eval_router(modelo, idx_eval)
            historia.append({
                "paso": paso, "pct": pct, "precision": prec,
                "acierto": acierto,
                "lm": historia[-1]["lm"] if historia else None,
                "aux": historia[-1]["aux"] if historia else None,
            })
        if paso == pasos:
            break
        i = torch.randint(0, len(datos) - T - 1, (B,))
        idx = torch.stack([datos[j:j + T + 1] for j in i])
        logits, _ = modelo(idx[:, :-1])
        lm = F.cross_entropy(logits.reshape(-1, vocab),
                            idx[:, 1:].reshape(-1))
        aux = modelo.perdida_aux()
        opt.zero_grad(set_to_none=True)
        (lm + aux).backward()
        if paso == 0:
            grad_router = float(torch.stack(
                [p.grad.norm() for p in router_params]).norm())
        opt.step()
        historia[-1]["lm"] = float(lm.detach())
        historia[-1]["aux"] = float(aux.detach())
    seg = time.perf_counter() - t0
    return {
        "pasos": pasos, "seg_total": seg, "seg_paso": seg / pasos,
        "grad_router_paso0": grad_router, "historia": historia,
    }


def main():
    texto = cargar_texto()
    tokens, vocab, nombre_tok = tokenizar(texto)
    print(f"wiki: {len(texto)} chars | tokenizer: {nombre_tok} | "
          f"tokens: {len(tokens)} | T={T}\n")

    r = medir(tokens, vocab)
    cab = ("tipo", "params", "cache/tok", "vistos/consulta", "% contexto", "ms")
    print(" | ".join(c.ljust(13) for c in cab))
    print("-" * 88)
    for tipo, f in r["filas"].items():
        vals = (tipo, f"{f['params']:,}", f["cache"], f"{f['vistos']:.1f}",
                f"{f['pct']:.1f}%", f"{f['ms']:.2f}")
        print(" | ".join(str(v).ljust(13) for v in vals))

    print("\nJaccard de máscaras (1 = iguales; MLA es densa causal):")
    for k, v in r["jaccard"].items():
        print(f"  {k:14s} {v:.3f}")
    print("\nPrecisión del ruteo y masa de atención capturada:")
    for tipo in r["precision"]:
        print(f"  {tipo:12s} precisión={r['precision'][tipo]:.3f}  "
              f"masa={r['masa'][tipo]:.3f}  acierto={r['acierto'][tipo]:.3f}")
    print("\nDiferencia relativa de salida (mismas Q/K/V/O):")
    for k, v in r["dif_salida"].items():
        print(f"  {k:14s} {v:.3f}")

    e = entrenar_router_rapido(tokens, vocab)
    print(f"\nRouter: {e['pasos']} pasos en {e['seg_total']:.2f}s "
          f"({1000 * e['seg_paso']:.0f} ms/paso) | "
          f"|grad router| paso0 = {e['grad_router_paso0']:.4f}")
    print(" paso |    lm  |   aux  | % contexto | precisión | acierto")
    for h in e["historia"]:
        lm = "-" if h["lm"] is None else f"{h['lm']:.3f}"
        aux = "-" if h["aux"] is None else f"{h['aux']:.4f}"
        print(f" {h['paso']:4d} | {lm:>6s} | {aux:>6s} | "
              f"{h['pct']:9.1f}% | {h['precision']:9.3f} | {h['acierto']:.3f}")


if __name__ == "__main__":
    main()
