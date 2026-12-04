# A Language Model Architecture Whose Initial Weights an LLM Can Write as Code

**Paper:** [preprints.org/manuscript/202611.3172](https://www.preprints.org/manuscript/202611.3172)
(DOI [10.20944/preprints202611.3172.v1](https://doi.org/10.20944/preprints202611.3172.v1)) · [Citation](#citation)

Most of this model's weights are produced by a program, not by gradient descent. An 8 GB bank of sparse tables is
over 97% of the model's stored bytes (7.96 GiB, against about 0.2 GB of network weights). A compiler computes it
before training starts, and it stays frozen during training. An LLM designed the compiler. It chose the 18
channels and what each one counts, the hashing, which keys to keep, and how values are encoded. The table values
themselves are statistics computed from the corpus. A 103M-parameter Transformer is then trained on top of the frozen
tables.

This repository contains the code and results for two methods.

1. **Table model (T).** A 103M-parameter Transformer reads an 8 GB bank of sparse hash tables at every position.
   The tables are compiled from 31.8B FineWeb-Edu tokens before any gradient step. They hold n-gram, skip-gram,
   synonym-cluster and concept statistics, plus dynamic in-context channels (induction, cache, repetition) and two
   hot-swappable rule channels. The network learns gates that mix the 18 table channels into its output logits, and
   one mid-depth Engram block that feeds table hits back into the hidden stream. It is then trained on 10B unseen
   tokens.
2. **Training-free edit layer for knowledge added after pretraining.** Each new fact is stored as (subject tokens,
   a hidden-state key, answer tokens). At inference the layer fires only when the subject span is in the context
   *and* the model's final hidden state matches the key (cosine >= tau). It then pushes the answer tokens at the
   output logits. No gradient step is taken, and neither the weights nor the tables change.

Both models are compared against a **no-table baseline (B)**: the same backbone and the same 10B-token schedule,
with the MLP widened to match the parameter count (103.34M vs 103.25M).

## Results

### Pretraining (10B tokens each)

FineWeb-Edu test perplexity (PPL) on 2,000 held-out documents, with context 1024 (both models use the same BPE-32k tokenizer).

| model | params | test PPL |
|---|---|---|
| **T (tables)** | 103.25M + 8 GB tables | **16.43** |
| B (no tables) | 103.34M | 17.88 |

Zero-shot benchmarks with lm-eval 0.4.13. We report acc_norm where the task has it and acc otherwise.

| task | T | B | T − B |
|---|---|---|---|
| SciQ | 77.3 | 73.9 | +3.4 |
| ARC-Easy | 51.1 | 51.3 | −0.3 |
| PIQA | 65.1 | 63.5 | +1.5 |
| HellaSwag | 36.5 | 35.8 | +0.7 |
| WinoGrande | 50.7 | 50.4 | +0.3 |
| OpenBookQA | 31.2 | 31.2 | 0.0 |
| BLiMP | 80.9 | 80.1 | +0.7 |
| ART | 56.5 | 54.0 | +2.5 |
| CSQA (cloze) | 31.7 | 29.7 | +2.0 |
| CBT-NE | 80.2 | 78.6 | +1.6 |
| **mean** | **56.11** | 54.87 | **+1.24** |

### Continual knowledge editing (WikiBigEdit T1, 10,000 sequential edits)

Facts are edited one batch of 100 after another, up to 10,000. Each method's hyperparameters were chosen on a
separate 500-fact dev split. Scoring is greedy generation with SQuAD-normalised exact match. *loc keep* is the share
of unrelated questions whose answer did not change. *ΔPPL* is the change in FineWeb-Edu val perplexity (before editing: 17.20 for T, 18.63 for B).

| method (after 10,000 edits) | update EM | rephrase EM | persona EM | loc keep | ΔPPL | dev-9 avg |
|---|---|---|---|---|---|---|
| **T + edit layer (proposed)** | **99.9** | **97.4** | **89.9** | **98.2** | **+0.0004** | **51.68** |
| T, full fine-tuning | 34.3 | 23.8 | 17.6 | 0.0 | +202.7 | 41.47 |
| T, rules written into the tables | 4.8 | 2.1 | 0.8 | 0.3 | +4.29 | 50.03 |
| B, full fine-tuning | 36.3 | 27.4 | 16.8 | 0.4 | +527.4 | 39.23 |
| B, LoRA | 23.9 | 16.0 | 9.4 | 0.4 | +1,386 | 33.07 |
| B, LoRA merged after each batch | 22.6 | 15.5 | 8.6 | 0.5 | +20,899 | 29.96 |

dev-9 is the mean accuracy over 9 development tasks. Before editing it is 51.69 for T and 51.33 for B. With the edit
layer, T scores 51.68 after 10,000 edits, because one ART question changed.

- With the edit layer, the first 10% of edits are still recalled at 99.6% after all 10,000. Editing takes 12 ms per
  fact on a T4.
- Weight-based editing behaves the same on T and B. Facts go in, but language modelling degrades.
- The selected gate is the raw cosine (tau 0.93) with no centring, so it needs no statistics of the prompt template.
  On dev it had the best score and did not fire once on the 300 FineWeb-Edu validation documents of the perplexity check.
  The best centred configuration fired 66 times there. After all 10,000 stream edits it fires 65 times on 2,000
  validation documents.
- **Scope.** The edit layer uses T's final hidden state but does not read or write the tables. It also runs on B without
  changes, and the smoke tests cover that case, but no B run is reported yet. These results show a strong editing method on T. They do not show that tables make editing easier.
  The method belongs to the retrieval / side-memory family (GRACE, Hartvigsen et al. 2023; WISE, Wang et al. 2024).
  It differs from them in three ways. It needs no training, it stores the answer as tokens, and it adds a
  subject-span trigger.
- **Limitations.** The layer fires only when the subject appears verbatim, so aliases are missed. Answers are emitted
  verbatim. Reverse ("who coaches X" → "which team does Y coach") and multi-hop questions are not answered from an
  edit.

Per-N curves and every dev configuration are in `results/editing/`.

## Repository layout

```
wtable/                 all model / training / evaluation code (flat modules, run as scripts)
  hash_ops.py             64-bit SplitMix hashes, bit-identical in NumPy (compiler) and PyTorch (runtime)
  sparse_engine.py        18-channel sparse table bank: lookup, fusion, hot-swap of rule channels
  kb_fw.py                PHRASE: / PAIR: / DEL_* rule parser and compiler for the rule channels
  model_fw.py             HybridFineWebLM: GQA + QK-norm + RoPE, document isolation, Engram block, gated fusion
  optim_fw.py             Muon (2-D matrices) + AdamW, warmup-stable-decay schedule
  data_fw.py              resumable FineWeb-Edu sample/100BT shard streaming (never touches compile shards)
  train_fw.py             trainer (single GPU, DDP, or TPU via torch_xla); --no-tables = baseline B
  compile_fw.py           phase 0: splits, BPE-32k tokenizer, PPMI/SVD-128 geometry, 1B-token pilot tables
  compile_scale_tpu.py    phase 1: C++/OpenMP map-reduce compiler for the 8 GB, 31.8B-token tables
  eval_common.py          document packing and perplexity evaluation ([eos] + doc + [eos], stride = context)
  lm_eval_wfw.py          lm-eval model wrapper ("wfw") for T and B
  eval_wfw_job.py         test perplexity + benchmark runner
  edit_overlay.py         the training-free edit layer
  edit_wbe.py             WikiBigEdit continual-editing harness (edit layer, FT, LoRA, LoRA-merge, table rules)
  test_local_smoke.py     CPU/GPU smoke tests (hash parity, causality, document isolation, KV cache, rule hot-swap)
  lm_tasks/               custom lm-eval tasks (ART, CBT, CODAH, CSQA-cloze, DPR, QASC, ScienceQA, WikiData QA)
assets/                 fixed tokenizer (bpe32k.json), split metadata, the 2,000 val / 2,000 test documents,
                        SHA-256 of all held-out documents
scripts/                train.sh, eval.sh, edit.sh, prepare_wikibigedit.py, summarize_results.py
results/                benchmark and editing JSONs behind every number above
```

## Reproducing

```bash
pip install -r requirements.txt
python wtable/test_local_smoke.py        # < 1 min, CPU or GPU
python scripts/summarize_results.py      # tables above, from results/
```

### 1. Compile the tables (CPU)

The tables are built once, before training, from FineWeb-Edu `sample/100BT` shards 0–41 (31.8B tokens). Training
starts at shard 42 (`assets/split_meta.json`), and the val/test documents are excluded by hash.

```bash
# phase 0: splits, tokenizer, SVD-128 geometry (the released assets/ already fix the splits and tokenizer)
python wtable/compile_fw.py --out-dir out_1b --ckpt-dir out_1b
# phase 1: geometry cache, then map over shard ranges (one process per range, can run on many machines), then merge
python wtable/compile_scale_tpu.py --mode geom  --base-1b-dir out_1b --out-dir geom
python wtable/compile_scale_tpu.py --mode map   --base-1b-dir out_1b --geom-dir geom --shard-start 0 --shard-end 2 --worker-id 0 --out-dir w00
python wtable/compile_scale_tpu.py --mode merge --base-1b-dir out_1b --geom-dir geom --worker-roots w00,w01,... --out-dir artifacts
```

The merge writes `artifacts/` (`tables_fw.pt` 7.96 GiB, `svd128.npy`, `bpe32k.json`, val/test docs, `split_meta.json`,
`custom_edits_*`), which is everything training needs. Map needs g++ with OpenMP. For the paper, 19 map workers
(2–4 shards each) ran on free cloud CPU VMs, and the merge took 5.4 h on a 30 GB RAM VM.

### 2. Pretrain

```bash
MODEL=T bash scripts/train.sh     # table model: one A100 40GB, ~116k tok/s, 23.6 h for 10B tokens
MODEL=B bash scripts/train.sh     # no-table baseline (paper: A100, then a TPU v6e-1 with DEVICE=xla)
```

Both models initialise their embeddings from `svd128.npy` (written by the table compiler), so B also needs
`artifacts/`, minus `tables_fw.pt`. Shards are downloaded from the Hub into `data/fw100bt` as needed. Re-running the same command resumes from the last
checkpoint. Tokens per step are fixed at 196,608. The schedule warms up for 1,000 steps, stays flat, and
ends with a 1−sqrt cooldown over the last 15%.

### 3. Evaluate

```bash
WEIGHTS=runs/train_T bash scripts/eval.sh
WEIGHTS=runs/train_B ART=assets bash scripts/eval.sh
```

### 4. Continual editing

```bash
python scripts/prepare_wikibigedit.py --out data/wbe_t1_prep.json   # 500 dev / 10,000 stream / 15,734 distractors
METHOD=overlay WEIGHTS=runs/train_T bash scripts/edit.sh
METHOD=ft      WEIGHTS=runs/train_B MODEL=B ART=assets bash scripts/edit.sh
METHOD=overlay WEIGHTS=runs/train_B MODEL=B ART=assets bash scripts/edit.sh   # edit layer on the baseline
```

Every run first selects hyperparameters on the dev split, then runs the 10,000-fact stream with the selected
configuration. For the edit layer, the 500 dev facts are shuffled among 9,500 unscored distractor edits, so the dev
split sees as many same-subject collisions as the stream. A configuration is only eligible if it raises val perplexity
by at most 0.63% (+0.107 PPL on T, +0.115 on B). If none qualifies, the highest dev score is selected anyway. This
happened for every weight-editing method on both T and B, since no fine-tuning or LoRA configuration stayed within
the bound. The smallest increase was +0.69% (+0.126 PPL on B).

The paper runs used Kaggle T4 GPUs (fp16) for all evaluation and editing. In fp16, B needs its MLP down-projection
in fp32 (`ReLU2MLP.fp16_safe`, applied automatically) to avoid overflow.

The edit layer can also be used directly.

```python
import sys, torch
sys.path.insert(0, "wtable")
from tokenizers import Tokenizer
from lm_eval_wfw import build_model
from edit_overlay import EditOverlay

tok = Tokenizer.from_file("assets/bpe32k.json")
enc = lambda s: tok.encode(s).ids
model = build_model("runs/train_T/weights_bf16.pt", "artifacts/tables_fw.pt",   # B: tables=None
                    "runs/train_T/train_metrics.json", "cuda").eval()

x = torch.tensor([[0] + enc("Question: Who is the head coach of Example FC?\nAnswer:")], device="cuda")
with torch.no_grad():
    key = model.forward_backbone_with_lookup(x)[0][0, -1]      # final hidden state at the last prompt token
ovl = EditOverlay(model.cfg.d_model, "cuda", eos_id=0, tau=0.93, margin=1.5)
ovl.add(("Example FC", "head coach"), [tuple(enc("Example FC")), tuple(enc(" Example FC"))],
        enc(" Jane Doe") + enc("\n"), key)
model.edit_overlay = ovl                                         # model.edit_overlay = None removes all edits
print(tok.decode(model.generate(x, max_new_tokens=8, temperature=0.0)[0, x.shape[1]:].tolist()))
```

`edit_wbe.py` also passes per-token word-boundary tables (`starts_alnum`, `ends_alnum`), so a subject never matches
inside a longer word.

## Pretrained checkpoints

The T and B weights (about 200 MB each) and the 8 GB table bank are not released yet. Links will be added here.

## Data and licences

- Pretraining and table data: [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (ODC-By).
  `assets/val_docs.jsonl` and `assets/test_docs.jsonl` are 2,000 documents each from it.
- Editing data: [WikiBigEdit](https://huggingface.co/datasets/lukasthede/WikiBigEdit) T1 (Apache-2.0).
- Code: MIT (see `LICENSE`).

## Citation

```bibtex
@article{202611.3172,
	doi = {10.20944/preprints202611.3172.v1},
	url = {https://doi.org/10.20944/preprints202611.3172.v1},
	year = 2026,
	month = {November},
	publisher = {Preprints},
	author = {Youngseong Kim},
	title = {A Language Model Architecture Whose Initial Weights an LLM Can Write as Code},
	journal = {Preprints}
}
```
