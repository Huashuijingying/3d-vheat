#!/usr/bin/env bash
# Resolution-fix chain (2026-09-20):
#   A) fixed_heat @ 32^3 -- completes the 2x2 {learned, fixed} x {16, 32}
#      (16^3 fixed_heat already exists: e6_fixed_heat_s0)
#   B) heat + frozen tau @ 16^3 -- tests whether preventing tau collapse
#      recovers the 16^3 gains (tau collapsed to ~0.05 in late layers).
# Then evaluates both.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
LOGDIR=experiments/results/heat_ablation_logs

# A: fixed heat at 32^3, matching the e7 pair protocol (sigma=0.05 small 100ep bs8 seed0)
setsid env -u PYTHONPATH "$PY" train_fields_scaled.py --voxel_mode gaussian --sigma 0.05 \
  --grid_size 32 --backbone small --epochs 100 --batch_size 8 --seed 0 \
  --diffusion fixed_heat --tag fields32_fixed_heat_100 \
  > "$LOGDIR/fields32_fixed_heat_100.out" 2>&1 &
P1=$!

# B: frozen-tau heat at 16^3, matching the pilot protocol (sigma=0.1 tiny 200ep bs16 seed0)
setsid env -u PYTHONPATH "$PY" train_fields_scaled.py --voxel_mode gaussian --sigma 0.1 \
  --grid_size 16 --backbone tiny --epochs 200 --batch_size 16 --seed 0 \
  --freeze-decay-temp --tag heatab_freeze_tau_s0 \
  > "$LOGDIR/heatab_freeze_tau_s0.out" 2>&1 &
P2=$!

wait $P1 $P2
echo "=== resolution-fix trainings done ($(date '+%F %T')) ==="

# Eval A: 6 axes at 32^3 bs8
env -u PYTHONPATH "$PY" -m experiments.eval_robustness \
  --ckpt checkpoints_fields32_fixed_heat_100/best_model.pth \
  --sigma 0.05 --grid 32 --backbone small --diffusion fixed_heat \
  --axes dropout coarse_quantize gaussian_noise fps outlier_replace rotation_yaw \
  --seeds 0 1 2 --batch-size 8 \
  --out experiments/results/e9_32_fixed_heat.json \
  > "$LOGDIR/e9_32_fixed_heat.out" 2>&1 &
# Eval B: 6 axes at 16^3 bs16 (frozen tau only affects training; eval arch = heat)
env -u PYTHONPATH "$PY" -m experiments.eval_robustness \
  --ckpt checkpoints_heatab_freeze_tau_s0/best_model.pth \
  --sigma 0.1 --grid 16 --backbone tiny \
  --axes dropout coarse_quantize gaussian_noise fps rotation_yaw rotation_so3 \
  --seeds 0 1 2 --batch-size 16 \
  --out experiments/results/e9_16_freeze_tau.json \
  > "$LOGDIR/e9_16_freeze_tau.out" 2>&1 &
wait
echo "=== resolution-fix chain done ($(date '+%F %T')) ==="
