#!/usr/bin/env bash
# ============================================================
# 3dvheat-ext · NQ 队列：cutmix 叠加臂（几何×频域互补性实证）
# 前置: 等 SR_k3_refresh.done（SNP 补臂完成）
# 动机: 10-12 cutmix 对照臂显示几何类损坏(dropout +31/fps +21)碾压
#   我方、频域类(quant16)我方碾压——叠加臂验证"可叠加性"主张的最强形态
# 配方: cutmix(50%触发) × DCT弱化(skip-jitter) × σ0.15
# 2026-10-14 补丁: FAIL 时写 ops/failed/<step>.failed（watchdog 见败不重挂）
# ============================================================
set -u
cd /srv/3dvheat-ext
LOG=ops/logs/chain_nq.log
PY=/home/zxy/anaconda3/envs/vHeat/bin/python
mkdir -p ops/logs ops/failed
export CUDA_VISIBLE_DEVICES=0

if [ ! -f ops/SR_k3_refresh.done ]; then
  echo "[$(date '+%F %T')] [NQ] 等待 SR_k3_refresh.done ..." >> "$LOG"
  while [ ! -f ops/SR_k3_refresh.done ]; do sleep 300; done
fi
echo "[$(date '+%F %T')] [NQ] SNP 补臂已收尾，cutmix 叠加臂开跑" >> "$LOG"

step () { local name=$1 done=$2; shift 2
  if [ -f "$done" ]; then echo "[$(date '+%F %T')] [NQ] 跳过 $name (done)" >> "$LOG"; return 0; fi
  echo "[$(date '+%F %T')] [NQ] 开始 $name" >> "$LOG"
  "$@" >> "ops/logs/${name}.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    touch "ops/failed/${name}.failed"
    echo "[$(date '+%F %T')] [NQ] FAIL $name rc=$rc（标记 ops/failed/${name}.failed，watchdog 停止重挂）" >> "$LOG"
    exit $rc
  fi
  touch "$done"; echo "[$(date '+%F %T')] [NQ] 完成 $name" >> "$LOG"
}

EVAL_SONN () { # $1=ckpt $2=sigma $3=out
  $PY experiments/eval_robustness.py --ckpt "$1" \
    --data-pts data/scanobjectnn_test_points.npy --data-lbl data/scanobjectnn_test_labels.npy \
    --num-classes 15 --voxel-mode gaussian --sigma "$2" --grid 32 --backbone small \
    --axes dropout coarse_quantize gaussian_noise fps rotation_yaw rotation_so3 \
    --batch-size 8 --out "$3"
}

SONN_ARGS="--voxel_mode gaussian --grid_size 32 --backbone small --num_classes 15 \
  --train_points data/scanobjectnn_train_points.npy --train_labels data/scanobjectnn_train_labels.npy \
  --test_points data/scanobjectnn_test_points.npy --test_labels data/scanobjectnn_test_labels.npy"

step NQ_sonn_cutmix_stack ops/NQ_sonn_cutmix_stack.done \
  $PY train_fields_scaled.py $SONN_ARGS --sigma 0.15 --epochs 200 --batch_size 8 --seed 0 \
    --no-amp \
    --cutmix \
    --dct-augment --dct-augment-skip jitter \
    --tag sonn_cutmix_stack_200
step NQ_sonn_cutmix_stack_eval ops/NQ_sonn_cutmix_stack_eval.done \
  EVAL_SONN checkpoints_sonn_cutmix_stack_200/best_model.pth 0.15 \
  experiments/results/scanobjectnn_robustness_cutmix_stack.json
step NQ_k3_refresh ops/NQ_k3_refresh.done \
  $PY experiments/report/k3_matrix.py

echo "[$(date '+%F %T')] [NQ] === cutmix 叠加队列完成 ===" >> "$LOG"
