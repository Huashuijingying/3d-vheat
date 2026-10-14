#!/usr/bin/env bash
# Robustness eval for the 4 leave-one-out DCTAug arms (max 3 concurrent).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
LOGDIR=experiments/results/heat_ablation_logs
eval_one() {
  comp=$1
  env -u PYTHONPATH "$PY" -m experiments.eval_robustness \
    --ckpt "checkpoints_heatab_dctaug_skip_${comp}_s0/best_model.pth" \
    --sigma 0.1 --grid 16 --backbone tiny --dct-augment \
    --axes dropout coarse_quantize gaussian_noise fps \
    --seeds 0 1 2 --batch-size 16 \
    --out "experiments/results/e5_dctaug_skip_${comp}.json" \
    > "$LOGDIR/eval_skip_${comp}.out" 2>&1
}
export -f eval_one; export PY LOGDIR
printf '%s\n' hf drop jitter band | xargs -P 3 -n 1 bash -c 'eval_one "$0"'
echo "=== ablation evals done ($(date '+%F %T')) ==="
