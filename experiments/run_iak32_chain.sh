#!/usr/bin/env bash
# 32^3 IAK pilot matching the e7 heat/none pair (sigma=0.05, small, 100ep, bs8, seed0).
# After training: gate-3 k-probe + 6-axis robustness eval (bs8 per protocol).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
LOGDIR=experiments/results/heat_ablation_logs
TAG=fields32_iak_100
CKPT=checkpoints_${TAG}/best_model.pth

env -u PYTHONPATH "$PY" train_fields_scaled.py --voxel_mode gaussian --sigma 0.05 \
  --grid_size 32 --backbone small --epochs 100 --batch_size 8 --seed 0 \
  --input-adaptive-k --tag "$TAG" > "$LOGDIR/${TAG}.out" 2>&1
echo "=== 32 IAK train done ($(date '+%F %T')) ==="

env -u PYTHONPATH "$PY" -m experiments.iak_k_probe \
  --ckpt "$CKPT" --sigma 0.05 --grid 32 --backbone small \
  --n-samples 128 --batch-size 8 --seed 0 \
  --out experiments/results/e8_32_iak_kprobe.json > "$LOGDIR/e8_32_iak_kprobe.out" 2>&1

env -u PYTHONPATH "$PY" -m experiments.eval_robustness \
  --ckpt "$CKPT" --sigma 0.05 --grid 32 --backbone small --input-adaptive-k \
  --axes dropout coarse_quantize gaussian_noise fps rotation_yaw rotation_so3 \
  --seeds 0 1 2 --batch-size 8 \
  --out experiments/results/e8_32_iak.json > "$LOGDIR/e8_32_iak.out" 2>&1
echo "=== 32 IAK chain done ($(date '+%F %T')) ==="
