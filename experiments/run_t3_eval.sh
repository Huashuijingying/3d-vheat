#!/usr/bin/env bash
# T3: evaluate sigma-dose checkpoints on the four E4 axes (batch 16!).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
LOGDIR=experiments/results/heat_ablation_logs
for S in 0.05 0.2; do
  (
    env -u PYTHONPATH "$PY" -m experiments.eval_robustness \
      --ckpt "checkpoints_heatab_sigma${S}_baseline_g16_tiny/best_model.pth" \
      --sigma "$S" --grid 16 --backbone tiny \
      --axes dropout coarse_quantize gaussian_noise fps \
      --seeds 0 1 2 --batch-size 16 \
      --out "experiments/results/d3_sigma${S}.json" > "$LOGDIR/d3_sigma${S}.out" 2>&1
  ) &
done
wait
echo "=== T3 evals done ($(date '+%F %T')) ==="
