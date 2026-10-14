#!/usr/bin/env bash
# Eval the 32^3 heat/none pair at the training batch (8) for a fair pair test.
# Runs sequentially to avoid VRAM contention; aborts if the OOM guard raised an alert.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
LOGDIR=experiments/results/heat_ablation_logs
if [ -f "$LOGDIR/OOM_ALERT.txt" ]; then
  echo "!!! OOM alert present, skipping pair eval:"
  cat "$LOGDIR/OOM_ALERT.txt"
  exit 4
fi
for d in heat none; do
  flags=""; [ "$d" = none ] && flags="--diffusion none"
  env -u PYTHONPATH "$PY" -m experiments.eval_robustness \
    --ckpt "checkpoints_fields32_${d}_100/best_model.pth" \
    --sigma 0.05 --grid 32 --backbone small $flags \
    --axes dropout coarse_quantize gaussian_noise fps outlier_replace rotation_yaw \
    --seeds 0 1 2 --batch-size 8 \
    --out "experiments/results/e7_32_${d}.json" > "$LOGDIR/e7_32_${d}.out" 2>&1 \
    || echo "!!! eval $d failed"
done
echo "=== 32 evals done ($(date '+%F %T')) ==="
