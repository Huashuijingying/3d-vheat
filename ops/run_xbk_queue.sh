#!/usr/bin/env bash
# ============================================================
# 3dvheat-ext · XBK 队列：公式臂 + 跨骨干臂（4070 收官追加，2026-10-14）
# 前置: 等 NQ_k3_refresh.done（cutmix 叠加队列完成）
# XB0 公式臂: M_total(ω) 频域响应实证（eval 级，~10min，挂真实 learned-τ 权重）
# XB1-3 跨骨干: VoxNet 系第二骨干（同 σ体素化+DCTAug 管线，experiments/voxnet.py）
#   三臂 {裸基线 σ0.05 / σ0.15 / DCT弱化×σ0.15} @ MN40-33类 1024pts bs8 200ep seed0
#   与 SONN vHeat 三臂（74.25/75.43/74.60）同构，判定=强损坏方向一致性
# 协议注记: num_classes=40（33类子集诚实标注，标签保持原 0-39 刻度，33 uniq）
# 失败: 写 ops/failed/<step>.failed 并退出（watchdog 见标记不重挂，人工处置）
# OOM: watchdog 会写 ops/oom/<step>.oom；带 oom 标记的步骤不重试（防死循环）
# ============================================================
set -u
cd /srv/3dvheat-ext
LOG=ops/logs/chain_xbk.log
PY=/home/zxy/anaconda3/envs/vHeat/bin/python
mkdir -p ops/logs ops/failed
export CUDA_VISIBLE_DEVICES=0

if [ ! -f ops/NQ_k3_refresh.done ]; then
  echo "[$(date '+%F %T')] [XBK] 等待 NQ_k3_refresh.done ..." >> "$LOG"
  while [ ! -f ops/NQ_k3_refresh.done ]; do sleep 300; done
fi
echo "[$(date '+%F %T')] [XBK] cutmix 叠加队列已收尾，公式臂+跨骨干臂开跑" >> "$LOG"

step () { local name=$1 done=$2; shift 2
  if [ -f "$done" ]; then echo "[$(date '+%F %T')] [XBK] 跳过 $name (done)" >> "$LOG"; return 0; fi
  if [ -f "ops/oom/${name}.oom" ]; then
    touch "ops/failed/${name}.failed"
    echo "[$(date '+%F %T')] [XBK] OOM 标记在案 $name，不重试（人工排查后删 ops/oom/${name}.oom 再清 failed 标记）" >> "$LOG"
    exit 3
  fi
  echo "[$(date '+%F %T')] [XBK] 开始 $name" >> "$LOG"
  "$@" >> "ops/logs/${name}.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    touch "ops/failed/${name}.failed"
    echo "[$(date '+%F %T')] [XBK] FAIL $name rc=$rc（标记 ops/failed/${name}.failed，watchdog 停止重挂）" >> "$LOG"
    exit $rc
  fi
  touch "$done"; echo "[$(date '+%F %T')] [XBK] 完成 $name" >> "$LOG"
}

EVAL_MN40 () { # $1=ckpt $2=sigma $3=out
  $PY experiments/eval_robustness.py --ckpt "$1" --arch voxnet --no-amp-eval \
    --data-pts data/modelnet40_test_points.npy --data-lbl data/modelnet40_test_labels.npy \
    --num-classes 40 --voxel-mode gaussian --sigma "$2" --grid 32 \
    --axes dropout coarse_quantize gaussian_noise fps rotation_yaw rotation_so3 \
    --batch-size 64 --out "$3"
}

MN40_ARGS="--model voxnet --voxel_mode gaussian --grid_size 32 --num_classes 40 \
  --train_points data/modelnet40_train_points.npy --train_labels data/modelnet40_train_labels.npy \
  --test_points data/modelnet40_test_points.npy --test_labels data/modelnet40_test_labels.npy"

step XB0_mtotal_verify ops/XB0_mtotal_verify.done \
  $PY experiments/spectral/m_total_verify.py \
    --ckpt checkpoints_sonn_s015_200/best_model.pth \
    --data-pts data/scanobjectnn_test_points.npy --data-lbl data/scanobjectnn_test_labels.npy \
    --num-classes 15 --batch 16 \
    --out experiments/results/m_total_verify.json

step XB1_voxnet_base ops/XB1_voxnet_base.done \
  $PY train_fields_scaled.py $MN40_ARGS --sigma 0.05 --epochs 200 --batch_size 8 --seed 0 \
    --no-amp --tag voxnet_mn40_base
step XB1_voxnet_base_eval ops/XB1_voxnet_base_eval.done \
  EVAL_MN40 checkpoints_voxnet_mn40_base/best_model.pth 0.05 \
  experiments/results/modelnet40_robustness_voxnet_base.json

step XB2_voxnet_s015 ops/XB2_voxnet_s015.done \
  $PY train_fields_scaled.py $MN40_ARGS --sigma 0.15 --epochs 200 --batch_size 8 --seed 0 \
    --no-amp --tag voxnet_mn40_s015
step XB2_voxnet_s015_eval ops/XB2_voxnet_s015_eval.done \
  EVAL_MN40 checkpoints_voxnet_mn40_s015/best_model.pth 0.15 \
  experiments/results/modelnet40_robustness_voxnet_s015.json

step XB3_voxnet_dctweak ops/XB3_voxnet_dctweak.done \
  $PY train_fields_scaled.py $MN40_ARGS --sigma 0.15 --epochs 200 --batch_size 8 --seed 0 \
    --no-amp --dct-augment --dct-augment-skip jitter --tag voxnet_mn40_dctweak
step XB3_voxnet_dctweak_eval ops/XB3_voxnet_dctweak_eval.done \
  EVAL_MN40 checkpoints_voxnet_mn40_dctweak/best_model.pth 0.15 \
  experiments/results/modelnet40_robustness_voxnet_dctweak.json

touch ops/XBK_final.done
echo "[$(date '+%F %T')] [XBK] === 公式臂+跨骨干队列完成 ===" >> "$LOG"
