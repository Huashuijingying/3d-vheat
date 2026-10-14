#!/usr/bin/env bash
# D4 convergence/variance matrix (master plan section 7): 4 arms x 3 seeds,
# 3-way parallel (GPU discipline: <=3 concurrent trainings).
#
# Usage: bash experiments/run_d4.sh
set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
LOGDIR=${LOGDIR:-experiments/results/heat_ablation_logs}
mkdir -p "$LOGDIR"

run_one() {
  arm=$1; seed=$2
  flags=""
  case "$arm" in
    none) flags="--diffusion none" ;;
    ideal) flags="--diffusion ideal" ;;
    static_alpha) flags="--static-alpha" ;;
  esac
  echo "=== [d4] arm=$arm seed=$seed flags=${flags:-<defaults>}"
  # shellcheck disable=SC2086
  "$PY" train_fields_scaled.py \
    --voxel_mode gaussian --sigma 0.1 --grid_size 16 --backbone tiny \
    --epochs 100 --batch_size 16 --seed "$seed" \
    --tag "heatab_d4_${arm}_s${seed}" $flags \
    > "$LOGDIR/d4_${arm}_s${seed}.out" 2>&1
}
export -f run_one
export PY LOGDIR

for arm in baseline none ideal static_alpha; do
  for s in 0 1 2; do
    echo "$arm $s"
  done
done | xargs -P 3 -n 2 bash -c 'run_one "$0" "$1"'

echo "=== D4 all runs finished ($(date '+%F %T')) ==="
"$PY" -m experiments.report.parse_d4 --logdir . --pattern 'logs_heatab_d4_*.txt'
