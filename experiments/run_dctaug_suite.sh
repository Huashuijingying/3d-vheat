#!/usr/bin/env bash
# DCTAug follow-ups: (a) baseline control seeds 1,2 (200ep, no aug);
# (b) DCTAug at sigma=0.2 (3 seeds). 3-way parallel via xargs.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
LOGDIR=experiments/results/heat_ablation_logs
run_one() {
  case "$1" in
    base1)  flags="";      sigma=0.1; tag="heatab_pilot_baseline_g16_tiny_s1"; seed=1 ;;
    base2)  flags="";      sigma=0.1; tag="heatab_pilot_baseline_g16_tiny_s2"; seed=2 ;;
    s02s0)  flags="--dct-augment"; sigma=0.2; tag="heatab_dctaug_s02_s0"; seed=0 ;;
    s02s1)  flags="--dct-augment"; sigma=0.2; tag="heatab_dctaug_s02_s1"; seed=1 ;;
    s02s2)  flags="--dct-augment"; sigma=0.2; tag="heatab_dctaug_s02_s2"; seed=2 ;;
  esac
  "$PY" train_fields_scaled.py --voxel_mode gaussian --sigma "$sigma" \
    --grid_size 16 --backbone tiny --epochs 200 --batch_size 16 --seed "$seed" \
    --tag "$tag" $flags > "$LOGDIR/suite_${1}.out" 2>&1
}
export -f run_one; export PY LOGDIR
printf '%s\n' base1 base2 s02s0 s02s1 s02s2 | xargs -P 3 -n 1 bash -c 'run_one "$0"'
echo "=== dctaug suite done ($(date '+%F %T')) ==="
