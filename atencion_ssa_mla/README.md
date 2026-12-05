# atencion_ssa_mla

Implementaciones de prueba de cuatro atenciones, con un modelo chico
para testearlas (`ModeloTest`, **4 capas**, **dim 256**, 8 cabezas):

| tipo | archivo | qué hace |
|---|---|---|
| `ssa` | `ssa.py` | Dispersa simple: ventana local causal + tokens globales (baseline posicional). |
| `ssa_router` | `ssa_router.py` | Estilo SubQ: router aprendido de baja dimensión en dos niveles (clusters → bloques), elige por contenido, más ventana local y globales. |
| `moba` | `moba.py` | MoBA/NSA: bloques con media de K, top-k bloques por `q·media(K)`, bloque actual siempre + globales. |
| `mla` | `mla.py` | Multi-head Latent Attention (DeepSeek-V2): KV comprimida + RoPE desacoplado, Q comprimida. |

Las tres dispersas comparten helpers en `comun.py` y todas soportan
caché incremental `(k, v[, ...])`.

## Entrenar el router de `ssa_router`

El top-k es discreto: la pérdida del LM **no** da gradiente a `w_qr`/`w_kr`.
La atención calcula una pérdida auxiliar de balanceo (estilo MoE/MoBA) en
`attn.aux`; se entrena con:

```python
loss = loss_lm + modelo.perdida_aux()
loss.backward()
```

LR sugerido: grupo AdamW propio para el router, `lr` 6e-4 a 1e-3, weight
decay 0.01 y `coef_aux` 0.01 (0.005–0.05). Sin la auxiliar el router se
queda en la inicialización.

La auxiliar tiene dos partes: balanceo (`aux_balanceo`, reparte el uso de
bloques) y **destilación de importancia** (`aux_importancia`): el router
aprende a imitar `q·media(K)` de la atención, que sí entrena el LM. Esa
segunda señal es la que mejora la precisión del ruteo.

Variantes (comparadas con `python -m atencion_ssa_mla.probar_router`):

- `peso_suave=True`: straight-through; la atención pesa los bloques
  elegidos con pesos diferenciables, así el LM entrena al router.
- `router_compartido=True`: router con las Q/K de la atención (MoBA).

## Métricas

```bash
python -m atencion_ssa_mla.metricas
```

Muestra parámetros, caché por token, tokens vistos por consulta, % del
contexto, bloques usados y ms de forward para los 4 tipos.

## Test con Wikipedia

```bash
python -m atencion_ssa_mla.test_wiki
```

Descarga ~16 KB de Wikipedia (cachea `wiki_16kb.txt`), tokeniza con el
bpe32k de HuggingFace del repo y mide sobre texto real: % de contexto
atendido, Jaccard entre máscaras de las variantes, diferencia relativa
de salida con las mismas proyecciones Q/K/V/O y velocidad.

## Correr los tests

```bash
python -m atencion_ssa_mla.test_atencion
```

o con pytest:

```bash
pytest atencion_ssa_mla/test_atencion.py
```

Verifican formas, causalidad, que la caché incremental dé lo mismo que
el forward completo, el tope de dispersión de cada mecanismo y que la
caché de MLA sea más chica que la de una atención multi-cabeza común.
