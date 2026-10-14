#!/usr/bin/env bash
# ============================================================
# 3dvheat-ext · SNP 补臂队列（SONN 双优配方的分割移植）
# 前置: 等 DQ_k3_refresh.done（蒸馏队列完成）
# 臂: DCT弱化(skip-jitter) × σ0.2 @ SNP——单变量对照 σ0.2 单旋钮（82.84）
# 假设: 分割逐点任务对高频敏感，全量 DCTAug 过猛微负，弱化转正
# BN 校准: train_shapenetpart.py 已内置（--dct-augment 时自动）
# 2026-10-14 补丁: FAIL 时写 ops/failed/<step>.failed（watchdog 见败不重挂）
# ============================================================
set -u
cd /srv/3dvheat-ext
LOG=ops/logs/chain_snp_repair.log
PY=/home/zxy/anaconda3/envs/vHeat/bin/python
mkdir -p ops/logs ops/failed
export CUDA_VISIBLE_DEVICES=0

if [ ! -f ops/DQ_k3_refresh.done ]; then
  echo "[$(date '+%F %T')] [SR] 等待 DQ_k3_refresh.done ..." >> "$LOG"
  while [ ! -f ops/DQ_k3_refresh.done ]; do sleep 300; done
fi
echo "[$(date '+%F %T')] [SR] 蒸馏队列已收尾，SNP 补臂开跑" >> "$LOG"

step () { local name=$1 done=$2; shift 2
  if [ -f "$done" ]; then echo "[$(date '+%F %T')] [SR] 跳过 $name (done)" >> "$LOG"; return 0; fi
  echo "[$(date '+%F %T')] [SR] 开始 $name" >> "$LOG"
  "$@" >> "ops/logs/${name}.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    touch "ops/failed/${name}.failed"
    echo "[$(date '+%F %T')] [SR] FAIL $name rc=$rc（标记 ops/failed/${name}.failed，watchdog 停止重挂）" >> "$LOG"
    exit $rc
  fi
  touch "$done"; echo "[$(date '+%F %T')] [SR] 完成 $name" >> "$LOG"
}

EVAL_SNP () { # $1=ckpt $2=sigma $3=out
  $PY experiments/eval_shapenetpart.py --ckpt "$1" \
    --test_points data/shapenetpart_test_points.npy --test_labels data/shapenetpart_test_labels.npy \
    --grid_size 32 --sigma "$2" --backbone small --num_classes 50 --batch_size 8 \
    --out "$3"
}

SNP_ARGS="--voxel_mode gaussian --grid_size 32 --backbone small --num_parts 50 --no-amp"

step SR_snp_dctweak_s02 ops/SR_snp_dctweak_s02.done \
  $PY train_shapenetpart.py $SNP_ARGS --sigma 0.2 --epochs 200 --batch_size 8 --seed 0 \
    --dct-augment --dct-augment-skip jitter --tag snp_dctweak_s02_200
step SR_snp_dctweak_s02_eval ops/SR_snp_dctweak_s02_eval.done \
  EVAL_SNP checkpoints_snp_dctweak_s02_200/best_model.pth 0.2 \
  experiments/results/shapenetpart_miou_dctweak_s02.json
step SR_snp_dctweak_s02_rob ops/SR_snp_dctweak_s02_rob.done \
  $PY experiments/eval_shapenetc.py --ckpt checkpoints_snp_dctweak_s02_200/best_model.pth \
    --grid_size 32 --sigma 0.2 --backbone small --num_classes 50 --batch_size 8 \
    --out experiments/results/shapenetc_dctweak_s02.json
step SR_k3_refresh ops/SR_k3_refresh.done \
  $PY experiments/report/k3_matrix.py

echo "[$(date '+%F %T')] [SR] === SNP 补臂队列完成 ===" >> "$LOG"
