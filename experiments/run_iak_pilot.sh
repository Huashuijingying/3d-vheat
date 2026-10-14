#!/usr/bin/env bash
# Input-adaptive-k pilot + fixed-heat control (vHeat-style static k).
# sigma=0.1, 16^3 tiny, 200ep, seed 0. Two trainings in parallel, then evals
# with the extended axes (incl. rotation) required by the acceptance gate.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
LOGDIR=experiments/results/heat_ablation_logs

"$PY" train_fields_scaled.py --voxel_mode gaussian --sigma 0.1 \
  --grid_size 16 --backbone tiny --epochs 200 --batch_size 16 --seed 0 \
  --diffusion fixed_heat --tag heatab_fixed_heat_s0 > "$LOGDIR/fixed_heat_s0.out" 2>&1 &
P1=$!
"$PY" train_fields_scaled.py --voxel_mode gaussian --sigma 0.1 \
  --grid_size 16 --backbone tiny --epochs 200 --batch_size 16 --seed 0 \
  --input-adaptive-k --tag heatab_iak_s0 > "$LOGDIR/iak_s0.out" 2>&1 &
P2=$!
wait $P1 $P2

AXES="dropout coarse_quantize gaussian_noise fps rotation_yaw rotation_so3"
env -u PYTHONPATH "$PY" -m experiments.eval_robustness \
  --ckpt checkpoints_heatab_fixed_heat_s0/best_model.pth \
  --sigma 0.1 --grid 16 --backbone tiny --diffusion fixed_heat \
  --axes $AXES --seeds 0 1 2 --batch-size 16 \
  --out experiments/results/e6_fixed_heat_s0.json > "$LOGDIR/e6_fixed_heat_s0.out" 2>&1 &
env -u PYTHONPATH "$PY" -m experiments.eval_robustness \
  --ckpt checkpoints_heatab_iak_s0/best_model.pth \
  --sigma 0.1 --grid 16 --backbone tiny --input-adaptive-k \
  --axes $AXES --seeds 0 1 2 --batch-size 16 \
  --out experiments/results/e6_iak_s0.json > "$LOGDIR/e6_iak_s0.out" 2>&1 &
wait
echo "=== IAK + fixed-heat pilots done ($(date '+%F %T')) ==="
