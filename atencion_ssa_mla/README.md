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
