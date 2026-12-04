#!/usr/bin/env bash
# Pretrain the table model (T) or the no-table baseline (B) on 10B FineWeb-Edu tokens, exactly as in the paper.
#   MODEL=T bash scripts/train.sh      # needs artifacts/ = table compiler output (tables_fw.pt, svd128.npy, ...)
#   MODEL=B bash scripts/train.sh      # same artifacts except tables_fw.pt (svd128.npy is still needed)
# Batch: tokens per optimizer step are fixed at 196,608 (= BATCH x ACCUM x 1024 x GPUs). The paper used BATCH 48 /
# ACCUM 4 on one A100 40GB (T, ~116k tok/s, 23.6 h). Smaller GPUs: lower BATCH, ACCUM is derived.
# Multi-GPU: NPROC=2 bash scripts/train.sh (torchrun). TPU: DEVICE=xla (baseline was continued on a TPU v6e-1).
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-T}; BATCH=${BATCH:-48}; NPROC=${NPROC:-1}; DEVICE=${DEVICE:-auto}
ART=${ART:-artifacts}; DATA=${DATA:-data/fw100bt}; OUT=${OUT:-runs/train_$MODEL}; CK=${CK:-runs/ckpt_$MODEL}
ACCUM=$(( 192 / (BATCH * NPROC) )); [ $ACCUM -lt 1 ] && ACCUM=1
ARCH="--model-size 100m --seq-len 1024 --unet-skips --mlp-act relu2 --logit-softcap 30 --zero-init-proj --embed-lr-mult 3"
if [ "$MODEL" = "B" ]; then ARCH="$ARCH --no-tables --d-ff 2144"; fi   # 103.34M vs T 103.25M params
if [ "$DEVICE" = "xla" ]; then EXTRA="--device xla --attn sdpa"; else EXTRA="--compile all --attn sdpa"; fi
LAUNCH="python"; [ "$NPROC" -gt 1 ] && LAUNCH="torchrun --nproc_per_node=$NPROC"
mkdir -p "$OUT" "$CK"
$LAUNCH wtable/train_fw.py --input-roots "$ART" "$CK" --out-dir "$OUT" --ckpt-dir "$CK" --data-dir "$DATA" \
  $ARCH $EXTRA --batch-size "$BATCH" --grad-accum "$ACCUM" \
  --target-tokens 9999876096 --eval-every-tokens 500000000 --warmup-steps 1000 --decay-frac 0.15 \
  --decay-shape 1-sqrt --min-lr-mult 0.0 --snapshot-every-tokens 250000000 --weight-avg lawa --save-decay-ckpt \
  --prefetch-shards 2 --max-hours "${MAX_HOURS:-40}" 2>&1 | tee -a "$OUT/train.log"
# Re-running the same command resumes from $CK/checkpoint.pt. Outputs: $OUT/weights_bf16.pt, train_metrics.json.
