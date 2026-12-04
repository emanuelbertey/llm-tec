# atencion_ssa_mla

Implementaciones de prueba de dos atenciones, con un modelo chico para
testearlas:

- **SSA** (`ssa.py`): atención causal dispersa = ventana local +
  tokens globales. Máscara booleana usada con
  `F.scaled_dot_product_attention`.
- **MLA** (`mla.py`): Multi-head Latent Attention estilo DeepSeek-V2
  (KV comprimida a una latente + RoPE desacoplado, Q también comprimida).
- **Modelo** (`modelo.py`): transformer mínimo de **4 capas** y
  **dim 256** (8 cabezas), configurable con `tipo="ssa"` o `"mla"`.

## Correr los tests

```bash
python -m atencion_ssa_mla.test_atencion
```

o con pytest:

```bash
pytest atencion_ssa_mla/test_atencion.py
```

Los tests verifican formas, causalidad, que la caché incremental dé lo
mismo que el forward completo, y que la caché de MLA sea más chica que
la de una atención multi-cabeza común.
