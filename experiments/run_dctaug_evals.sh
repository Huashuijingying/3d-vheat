#!/usr/bin/env bash
# Robustness eval of the 3 DCTAug checkpoints (same protocol as T3).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
LOGDIR=experiments/results/heat_ablation_logs
for s in 0 1 2; do
  (
    env -u PYTHONPATH "$PY" -m experiments.eval_robustness \
      --ckpt "checkpoints_heatab_dctaug_s${s}/best_model.pth" \
      --sigma 0.1 --grid 16 --backbone tiny --dct-augment \
      --axes dropout coarse_quantize gaussian_noise fps \
      --seeds 0 1 2 --batch-size 16 \
      --out "experiments/results/e5_dctaug_s${s}.json" > "$LOGDIR/dctaug_eval_s${s}.out" 2>&1
  ) &
done
wait
echo "=== DCTAug evals done ($(date '+%F %T')) ==="
