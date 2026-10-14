#!/usr/bin/env bash
# ============================================================
# 3dvheat-ext · 双视角蒸馏队列（独立 wait 链，不动运行中的 ext_queue 脚本）
# 前置: 等 Q7_k3_refresh.done（ext_queue 全部落盘）
# 学生: EMA 臂权重起步（鲁棒最强 43.8/44.8, clean 73.59）+ EMA 臂同款
#       训练配置（σ0.15 + skip-jitter DCTAug，鲁棒来源不动）
# 老师: σ0.15 臂（clean 最高 75.43, 冻结）
# 设计: 每步 增强视角 CE（保鲁棒）+ 干净视角 KL 蒸馏（拉 clean）
#       推理开销=0（蒸馏只发生在训练期）
# 止损线: clean < 74.0 不进主表（附录消融）
# ============================================================
set -u
cd /srv/3dvheat-ext
LOG=ops/logs/chain_distill.log
PY=/home/zxy/anaconda3/envs/vHeat/bin/python
mkdir -p ops/logs
export CUDA_VISIBLE_DEVICES=0

if [ ! -f ops/Q7_k3_refresh.done ]; then
  echo "[$(date '+%F %T')] [DQ] 等待 Q7_k3_refresh.done ..." >> "$LOG"
  while [ ! -f ops/Q7_k3_refresh.done ]; do sleep 300; done
fi
echo "[$(date '+%F %T')] [DQ] ext_queue 已收尾，双视角蒸馏开跑" >> "$LOG"

step () { local name=$1 done=$2; shift 2
  if [ -f "$done" ]; then echo "[$(date '+%F %T')] [DQ] 跳过 $name (done)" >> "$LOG"; return 0; fi
  echo "[$(date '+%F %T')] [DQ] 开始 $name" >> "$LOG"
  "$@" >> "ops/logs/${name}.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "[$(date '+%F %T')] [DQ] FAIL $name rc=$rc" >> "$LOG"
    grep -m1 -B2 'CUDA out of memory' "ops/logs/${name}.out" >> "$LOG" 2>/dev/null
    exit $rc
  fi
  touch "$done"; echo "[$(date '+%F %T')] [DQ] 完成 $name" >> "$LOG"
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

step DQ_sonn_distill ops/DQ_sonn_distill.done \
  $PY train_fields_scaled.py $SONN_ARGS --sigma 0.15 --epochs 30 --batch_size 8 --seed 0 \
    --lr 2e-4 --no-amp \
    --dct-augment --dct-augment-skip jitter \
    --init-from checkpoints_sonn_dctweak_ema_200/best_model_ema.pth \
    --kd-teacher checkpoints_sonn_s015_200/best_model.pth \
    --kd-alpha 1.0 --kd-temp 4.0 \
    --tag sonn_distill_dv_30
step DQ_sonn_distill_eval ops/DQ_sonn_distill_eval.done \
  EVAL_SONN checkpoints_sonn_distill_dv_30/best_model.pth 0.15 experiments/results/scanobjectnn_robustness_distill.json
step DQ_k3_refresh ops/DQ_k3_refresh.done \
  $PY experiments/report/k3_matrix.py

echo "[$(date '+%F %T')] [DQ] === 双视角蒸馏队列完成 ===" >> "$LOG"
