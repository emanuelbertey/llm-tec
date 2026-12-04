#!/usr/bin/env bash
# Continual knowledge editing on WikiBigEdit T1 (dev selection -> 10,000-fact sequential stream).
#   python scripts/prepare_wikibigedit.py --out data/wbe_t1_prep.json      # once
#   METHOD=overlay WEIGHTS=runs/train_T bash scripts/edit.sh                # proposed: training-free edit layer (T)
#   METHOD=ft      WEIGHTS=runs/train_T bash scripts/edit.sh                # full fine-tuning (T or B)
#   METHOD=ft      WEIGHTS=runs/train_B MODEL=B ART=assets bash scripts/edit.sh
#   METHOD=overlay MODEL=B ART=assets ...                    # the same edit layer on the no-table baseline
#   METHOD=lora | lora_merge  (MODEL=B in the paper)       METHOD=wsp_rules  (old table-native rules, T only)
# Hyperparameters are chosen on the 500-fact dev split only (500 dev edits mixed among 9,500 unscored distractor
# edits for the overlay); the stream is the reported test. LIMIT=6 = quick smoke run.
set -euo pipefail
cd "$(dirname "$0")/.."
METHOD=${METHOD:-overlay}; MODEL=${MODEL:-T}; WEIGHTS=${WEIGHTS:?folder with weights_bf16.pt + train_metrics.json}
ART=${ART:-artifacts}; DATA=${DATA:-data/wbe_t1_prep.json}; OUT=${OUT:-runs/edit_${MODEL}_$METHOD}
case $METHOD in
  overlay) M=wsp_v2; DEV='{"mode": "dev", "method": "wsp_v2", "distract": 9500, "grid": [
      {"tau": 0.45, "center": true, "margin": 1.5, "window": 64}, {"tau": 0.55, "center": true, "margin": 1.5, "window": 64},
      {"tau": 0.65, "center": true, "margin": 1.5, "window": 64}, {"tau": 0.75, "center": true, "margin": 1.5, "window": 64},
      {"tau": 0.93, "center": false, "margin": 1.5, "window": 64}, {"tau": 0.97, "center": false, "margin": 1.5, "window": 64}]}' ;;
  ft) M=ft; DEV='{"mode": "dev", "method": "ft", "grid": [
      {"lr": 3e-05, "steps": 5, "box": 0}, {"lr": 3e-05, "steps": 5, "box": 0.0005}, {"lr": 3e-05, "steps": 20, "box": 0},
      {"lr": 3e-05, "steps": 20, "box": 0.0005}, {"lr": 0.0003, "steps": 5, "box": 0}, {"lr": 0.0003, "steps": 5, "box": 0.0005},
      {"lr": 0.0003, "steps": 20, "box": 0}, {"lr": 0.0003, "steps": 20, "box": 0.0005}]}' ;;
  lora) M=lora; DEV='{"mode": "dev", "method": "lora", "grid": [
      {"lr": 0.0003, "steps": 10, "r": 4}, {"lr": 0.0003, "steps": 30, "r": 4}, {"lr": 0.001, "steps": 10, "r": 4},
      {"lr": 0.001, "steps": 30, "r": 4}]}' ;;
  lora_merge) M=lora_merge; DEV='{"mode": "dev", "method": "lora_merge", "grid": [
      {"lr": 0.0003, "steps": 10, "r": 4, "merge": 0.25}, {"lr": 0.0003, "steps": 10, "r": 4, "merge": 1.0},
      {"lr": 0.0003, "steps": 30, "r": 4, "merge": 0.25}, {"lr": 0.0003, "steps": 30, "r": 4, "merge": 1.0},
      {"lr": 0.001, "steps": 10, "r": 4, "merge": 0.25}, {"lr": 0.001, "steps": 10, "r": 4, "merge": 1.0},
      {"lr": 0.001, "steps": 30, "r": 4, "merge": 0.25}, {"lr": 0.001, "steps": 30, "r": 4, "merge": 1.0}]}' ;;
  wsp_rules) [ "$MODEL" = "T" ] || { echo "wsp_rules needs MODEL=T (it writes into the tables)"; exit 1; }; M=wsp; DEV='{"mode": "dev", "method": "wsp", "grid": [
      {"rules": "a", "replace": false}, {"rules": "ab", "replace": false}, {"rules": "abc", "replace": false},
      {"rules": "a", "replace": true}, {"rules": "ab", "replace": true}, {"rules": "abc", "replace": true}]}' ;;
  *) echo "unknown METHOD $METHOD"; exit 1 ;;
esac
PLAN="[{\"mode\": \"base\"}, $DEV, {\"mode\": \"run\", \"method\": \"$M\", \"hp\": \"best\"}]"
python wtable/edit_wbe.py --model "$MODEL" --art "$ART" --weights "$WEIGHTS/weights_bf16.pt" \
  --config "$WEIGHTS/train_metrics.json" --tok "$ART/bpe32k.json" --val_docs "$ART/val_docs.jsonl" --data "$DATA" \
  --out "$OUT" --plan "$PLAN" ${LIMIT:+--limit $LIMIT}
# OUT/base.json (pre-edit), OUT/dev_<method>.json (grid + best_hp), OUT/run_<method>.json (N = 10, 100, 1k, 10k).
