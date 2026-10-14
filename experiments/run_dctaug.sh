#!/usr/bin/env bash
# DCT-domain augmentation arm: 3 seeds, sigma=0.1, 16^3 tiny, 200 epochs.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
LOGDIR=experiments/results/heat_ablation_logs
run_one() {
  s=$1
  "$PY" train_fields_scaled.py --voxel_mode gaussian --sigma 0.1 \
    --grid_size 16 --backbone tiny --epochs 200 --batch_size 16 \
    --seed "$s" --dct-augment --tag "heatab_dctaug_s${s}" \
    > "$LOGDIR/dctaug_s${s}.out" 2>&1
}
export -f run_one
export PY LOGDIR
printf '%s\n' 0 1 2 | xargs -P 3 -n 1 bash -c 'run_one "$0"'
echo "=== DCTAug training done ($(date '+%F %T')) ==="
