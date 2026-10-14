#!/usr/bin/env bash
# T5: latency/memory/throughput matrix (tiny/small x 16/32/64) + FLOPs matrix.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
LOGDIR=experiments/results/heat_ablation_logs
run_one() {
  grid=$1; backbone=$2
  env -u PYTHONPATH "$PY" -m experiments.efficiency.measure_efficiency \
    --grid "$grid" --backbone "$backbone" --sigma 0.2 \
    --batch-sizes 1 16 64 --iters 30 --warmup 10 \
    --out "experiments/results/efficiency_${backbone}_g${grid}.json" \
    > "$LOGDIR/eff_${backbone}_g${grid}.out" 2>&1 || \
  env -u PYTHONPATH "$PY" -m experiments.efficiency.measure_efficiency \
    --grid "$grid" --backbone "$backbone" --sigma 0.2 \
    --batch-sizes 1 8 32 --iters 30 --warmup 10 \
    --out "experiments/results/efficiency_${backbone}_g${grid}.json" \
    >> "$LOGDIR/eff_${backbone}_g${grid}.out" 2>&1
}
export -f run_one; export PY LOGDIR
for g in 16 32 64; do for b in tiny small; do echo "$g $b"; done; done \
  | xargs -P 2 -n 2 bash -c 'run_one "$0" "$1"'
env -u PYTHONPATH "$PY" -m experiments.efficiency.flops_matrix \
  --sigma 0.2 --grids 16 32 64 --backbones tiny small \
  --out experiments/results/flops_matrix.json > "$LOGDIR/flops_matrix.out" 2>&1
echo "=== efficiency matrix done ($(date '+%F %T')) ==="
