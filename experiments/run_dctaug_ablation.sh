#!/usr/bin/env bash
# DCTAugment leave-one-out ablation (seed 0, sigma=0.1, 16^3 tiny, 200ep).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
LOGDIR=experiments/results/heat_ablation_logs
run_one() {
  comp=$1
  "$PY" train_fields_scaled.py --voxel_mode gaussian --sigma 0.1 \
    --grid_size 16 --backbone tiny --epochs 200 --batch_size 16 --seed 0 \
    --dct-augment --dct-augment-skip "$comp" \
    --tag "heatab_dctaug_skip_${comp}_s0" > "$LOGDIR/ablate_${comp}.out" 2>&1
}
export -f run_one; export PY LOGDIR
printf '%s\n' hf drop jitter band | xargs -P 3 -n 1 bash -c 'run_one "$0"'
echo "=== dctaug ablation done ($(date '+%F %T')) ==="
