#!/usr/bin/env bash
# Cross-backbone decoupling for the resolution/informativity story.
#
# Current evidence: 16^3 used the tiny backbone, 32^3 used small -- so
# "learned tau collapses at low resolution" is confounded with capacity.
# Decisive single experiment: 16^3 with the SMALL backbone (same capacity as
# the 32^3 runs). If tau still collapses -> resolution, not capacity.
#
# Waits for the running resolution-fix chain to finish, then:
#   1) trains 16^3 small heat + none (sigma=0.1, 200ep, bs16, seed0)
#   2) evals both on 6 axes (bs16)
#   3) dumps tau for the heat checkpoint
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
LOGDIR=experiments/results/heat_ablation_logs
OUT=experiments/results

# 1) wait for the resolution-fix chain
while pgrep -f "[r]un_resolution_fix.sh" > /dev/null; do
  sleep 60
done
echo "=== cross-backbone: resolution-fix chain finished, starting ($(date '+%F %T')) ==="

# 2) train heat + none at 16^3 small in parallel
setsid env -u PYTHONPATH "$PY" train_fields_scaled.py --voxel_mode gaussian --sigma 0.1 \
  --grid_size 16 --backbone small --epochs 200 --batch_size 16 --seed 0 \
  --tag heatab_x16small_heat_s0 > "$LOGDIR/heatab_x16small_heat_s0.out" 2>&1 &
P1=$!
setsid env -u PYTHONPATH "$PY" train_fields_scaled.py --voxel_mode gaussian --sigma 0.1 \
  --grid_size 16 --backbone small --epochs 200 --batch_size 16 --seed 0 \
  --diffusion none --tag heatab_x16small_none_s0 > "$LOGDIR/heatab_x16small_none_s0.out" 2>&1 &
P2=$!
wait $P1 $P2
echo "=== cross-backbone trainings done ($(date '+%F %T')) ==="

# 3) evals (6 axes, bs16) + tau dump
env -u PYTHONPATH "$PY" -m experiments.eval_robustness \
  --ckpt checkpoints_heatab_x16small_heat_s0/best_model.pth \
  --sigma 0.1 --grid 16 --backbone small \
  --axes dropout coarse_quantize gaussian_noise fps rotation_yaw rotation_so3 \
  --seeds 0 1 2 --batch-size 16 \
  --out "$OUT/e10_16small_heat.json" > "$LOGDIR/e10_16small_heat.out" 2>&1 &
EV1=$!
env -u PYTHONPATH "$PY" -m experiments.eval_robustness \
  --ckpt checkpoints_heatab_x16small_none_s0/best_model.pth \
  --sigma 0.1 --grid 16 --backbone small --diffusion none \
  --axes dropout coarse_quantize gaussian_noise fps rotation_yaw rotation_so3 \
  --seeds 0 1 2 --batch-size 16 \
  --out "$OUT/e10_16small_none.json" > "$LOGDIR/e10_16small_none.out" 2>&1 &
EV2=$!
wait $EV1 $EV2

env -u PYTHONPATH "$PY" -m experiments.inspect_heat_tau \
  --ckpt "16small-heat=checkpoints_heatab_x16small_heat_s0/best_model.pth" \
  --ckpt "16small-none=checkpoints_heatab_x16small_none_s0/best_model.pth" \
  --out experiments/results/heat_tau_16small.json > "$LOGDIR/tau_16small.out" 2>&1

echo "=== cross-backbone chain done ($(date '+%F %T')) ==="
