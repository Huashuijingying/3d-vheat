#!/usr/bin/env bash
# Decisive heat-vs-none pair at the paper resolution (32^3 small, 100ep, bs8).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
LOGDIR=experiments/results/heat_ablation_logs
run_one() {
  d=$1; flags=""
  [ "$d" = none ] && flags="--diffusion none"
  "$PY" train_fields_scaled.py --voxel_mode gaussian --sigma 0.05 \
    --grid_size 32 --backbone small --epochs 100 --batch_size 8 --seed 0 \
    --tag "fields32_${d}_100" $flags > "$LOGDIR/fields32_${d}.out" 2>&1
}
export -f run_one; export PY LOGDIR
printf 'heat\nnone\n' | xargs -P 2 -n 1 bash -c 'run_one "$0"'
echo "=== 32 pair done ($(date '+%F %T')) ==="
