#!/usr/bin/env bash
# E4 pipeline automation:
#   1. wait for running pilot trainings (baseline/none/ideal/steps2) to finish
#   2. run full robustness verification (full test set, 3 seeds) on the final checkpoints
#   3. queue the decay-sharpness dose runs (sharp050/sharp200/sharp400) in parallel
#   4. wait for them, then run their full verification too
#
# Logs: experiments/results/heat_ablation_logs/post_pipeline.log
set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
LOG=experiments/results/heat_ablation_logs/post_pipeline.log
OUT=experiments/results
mkdir -p "$OUT" experiments/results/heat_ablation_logs

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
wait_train() {
  while pgrep -f "train_fields_scaled.py" > /dev/null; do sleep 60; done
}

COMMON="--data-pts data/modelnet40_test_points.npy --data-lbl data/modelnet40_test_labels.npy \
--sigma 0.1 --grid 16 --backbone tiny --axes dropout coarse_quantize gaussian_noise fps \
--seeds 0 1 2 --batch-size 128 --device cuda"

log "waiting for pilot trainings (baseline/none/ideal/steps2)..."
wait_train
log "pilot trainings done; running full verification"
for v in baseline none ideal steps2; do
  cp -f "checkpoints_heatab_pilot_${v}_g16_tiny/best_model.pth" "/tmp/final_${v}.pth"
done
env -u PYTHONPATH $PY -m experiments.eval_robustness --ckpt /tmp/final_baseline.pth \
  --out "$OUT/e4_full_baseline.json" $COMMON >> "$LOG" 2>&1
env -u PYTHONPATH $PY -m experiments.eval_robustness --ckpt /tmp/final_none.pth \
  --diffusion none --out "$OUT/e4_full_none.json" $COMMON >> "$LOG" 2>&1
env -u PYTHONPATH $PY -m experiments.eval_robustness --ckpt /tmp/final_ideal.pth \
  --diffusion ideal --out "$OUT/e4_full_ideal.json" $COMMON >> "$LOG" 2>&1
env -u PYTHONPATH $PY -m experiments.eval_robustness --ckpt /tmp/final_steps2.pth \
  --diffusion-steps 2 --out "$OUT/e4_full_steps2.json" $COMMON >> "$LOG" 2>&1
log "full verification done (e4_full_*.json)"

log "launching decay-sharpness dose runs"
for v in sharp050 sharp200 sharp400; do
  setsid env -u PYTHONPATH PY="$PY" GRID=16 BACKBONE=tiny EPOCHS=200 SIGMA=0.1 BATCH=16 \
    LOGDIR=experiments/results/heat_ablation_logs TAGPREFIX=heatab_pilot \
    bash experiments/run_heat_ablation.sh "$v" < /dev/null >> "$LOG" 2>&1 &
done
wait_train
log "sharpness runs done; running their verification"
cp -f checkpoints_heatab_pilot_sharp050_g16_tiny/best_model.pth /tmp/final_sharp050.pth
cp -f checkpoints_heatab_pilot_sharp200_g16_tiny/best_model.pth /tmp/final_sharp200.pth
cp -f checkpoints_heatab_pilot_sharp400_g16_tiny/best_model.pth /tmp/final_sharp400.pth
env -u PYTHONPATH $PY -m experiments.eval_robustness --ckpt /tmp/final_sharp050.pth \
  --diffusion-sharpness 0.5 --out "$OUT/e4_full_sharp050.json" $COMMON >> "$LOG" 2>&1
env -u PYTHONPATH $PY -m experiments.eval_robustness --ckpt /tmp/final_sharp200.pth \
  --diffusion-sharpness 2.0 --out "$OUT/e4_full_sharp200.json" $COMMON >> "$LOG" 2>&1
env -u PYTHONPATH $PY -m experiments.eval_robustness --ckpt /tmp/final_sharp400.pth \
  --diffusion-sharpness 4.0 --out "$OUT/e4_full_sharp400.json" $COMMON >> "$LOG" 2>&1
log "ALL DONE"
