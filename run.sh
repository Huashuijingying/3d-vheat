#!/bin/bash
# 3D-vHeat Gaussian Field Training Script
# Reproduces the 79.52% ModelNet40 result

set -e

MODE=${1:-gaussian}
SIGMA=${2:-0.05}
EPOCHS=${3:-200}
BATCH=${4:-8}
LR=${5:-1e-3}

echo "=========================================="
echo " 3D-vHeat Training"
echo " Mode:     $MODE (σ=$SIGMA)"
echo " Epochs:   $EPOCHS"
echo " Batch:    $BATCH"
echo " LR:       $LR"
echo "=========================================="

python3 train_fields.py \
    --voxel_mode "$MODE" \
    --sigma "$SIGMA" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH" \
    --lr "$LR"
