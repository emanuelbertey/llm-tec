#!/usr/bin/env bash
# Test BPB + zero-shot benchmarks (lm-eval 0.4.13, custom tasks in wtable/lm_tasks).
#   WEIGHTS=runs/train_T bash scripts/eval.sh            # T: ART must also hold tables_fw.pt
#   WEIGHTS=runs/train_B ART=assets bash scripts/eval.sh  # B needs only bpe32k.json + test_docs.jsonl
# WEIGHTS = folder with weights_bf16.pt and train_metrics.json (written by train_fw.py).
set -euo pipefail
cd "$(dirname "$0")/.."
WEIGHTS=${WEIGHTS:?folder with weights_bf16.pt + train_metrics.json}; ART=${ART:-artifacts}
OUT=${OUT:-runs/eval_$(basename "$WEIGHTS")}; BATCH=${BATCH:-32}
MAIN=sciq,arc_easy,piqa,hellaswag,winogrande,openbookqa,blimp,art,csqa_cloze,cbt_ne   # paper main table
FINAL=lambada_openai,arc_challenge                                                      # rest of the original final suite
DEV=qasc,scienceqa_nat,social_iqa,xstorycloze_en,cbt_cn,codah                           # rest of the dev suite
DIAG=qa_wikidata,dpr,mmlu_continuation                                                  # diagnostics
export HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false
python wtable/eval_wfw_job.py --art "$ART" --weights "$WEIGHTS/weights_bf16.pt" --config "$WEIGHTS/train_metrics.json" \
  --out "$OUT" --tasks "${TASKS:-$MAIN,$FINAL,$DEV,$DIAG}" --tag all --batch "$BATCH" --bpb ${LIMIT:+--limit $LIMIT}
# OUT/<task>.json per task, OUT/summary_all.json. Qwen reference BPB:
#   python wtable/eval_bpb_hf.py --model Qwen/Qwen3.5-0.8B --sets test=assets/test_docs.jsonl --out runs/qwen_bpb.json
