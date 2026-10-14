#!/usr/bin/env bash
# W 阶段链（SONN 冲刺）: a) 等 R 链完成 b) SONN 冲刺臂 300ep+EMA+DCTAug+σ0.2
#   c) 6 轴鲁棒性评估 d) TTA 评估（w300 与 flagship 两个 ckpt）e) tar 备份。
# 幂等：每步有 .done 标记，重跑跳过已完成步骤；整链完成写 ops/all_w.done。
# 前置：ops/all_r.done 出现前原地等待（默认最长 168h，W_MAX_WAIT_HOURS 可覆盖）。
# 启动方式（确认 R 链在跑或已完成后再启动）:
#   setsid nohup bash ops/chain_w_phase.sh >/dev/null 2>&1 &
set -u
cd /srv/3dvheat-ext
LOG=ops/logs/chain_w.log
mkdir -p ops/logs
PY=/home/zxy/anaconda3/envs/vHeat/bin/python
export CUDA_VISIBLE_DEVICES=0
TAG=sonn_w300
CKPT=checkpoints_${TAG}/best_model.pth
FLAGSHIP_CKPT=checkpoints_sonn_pb_t50_rs_flagship_200/best_model.pth
ROBUST_JSON=experiments/results/scanobjectnn_robustness_w300.json
TTA_W300_JSON=experiments/results/sonn_tta_w300.json
TTA_FLAGSHIP_JSON=experiments/results/sonn_tta_flagship.json
BACKUP_DIR=${BACKUP_DIR:-/srv/backup_3dvheat_ext}
GATE_CLEAN_ACC=0.75   # 与 100ep/200ep 链一致的预注册验收门控（仅记录，不中断）

log() { echo "[$(date '+%F %T')] [W] $*" >> "$LOG"; }

step () { # $1=name $2=done-file $3...=cmd
  local name=$1 done=$2; shift 2
  if [ -f "$done" ]; then log "跳过 $name (done)"; return 0; fi
  log "开始 $name"
  "$@" >> "ops/logs/${name}.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    log "FAIL $name rc=$rc（详见 ops/logs/${name}.out）"
    grep -m1 -B2 'CUDA out of memory' "ops/logs/${name}.out" >> "$LOG" 2>/dev/null
    exit $rc
  fi
  touch "$done"
  log "完成 $name"
}

# ---- a) 等 R 链完成（R 链产出 flagship ckpt 供本链 TTA 使用） ----------------
MAX_WAIT_H=${W_MAX_WAIT_HOURS:-168}
waited=0
until [ -f ops/all_r.done ]; do
  if [ "$waited" -ge $((MAX_WAIT_H * 6)) ]; then
    log "FAIL: 等待 ops/all_r.done 超过 ${MAX_WAIT_H}h，放弃（R 链疑似卡死，人工检查）"
    exit 1
  fi
  [ $((waited % 6)) -eq 0 ] && log "等待 R 链（ops/all_r.done），已等 $((waited / 6))h"
  sleep 600
  waited=$((waited + 1))
done
log "检测到 ops/all_r.done，开始 W 阶段"

# ---- b) SONN 冲刺臂：300ep + EMA + DCTAug + σ0.2 -----------------------------
step W1_sonn_w300 ops/W1_sonn_w300.done \
  $PY train_fields_scaled.py --voxel_mode gaussian --sigma 0.2 --grid_size 32 \
    --backbone small --epochs 300 --batch_size 8 --seed 0 --num_classes 15 \
    --dct-augment --ema \
    --train_points data/scanobjectnn_train_points.npy \
    --train_labels data/scanobjectnn_train_labels.npy \
    --test_points  data/scanobjectnn_test_points.npy \
    --test_labels  data/scanobjectnn_test_labels.npy \
    --tag "$TAG"

# ---- c) 6 轴鲁棒性评估 --------------------------------------------------------
step W2_w300_eval ops/W2_w300_eval.done \
  $PY experiments/eval_robustness.py \
    --ckpt "$CKPT" \
    --data-pts data/scanobjectnn_test_points.npy \
    --data-lbl data/scanobjectnn_test_labels.npy \
    --num-classes 15 --voxel-mode gaussian --sigma 0.2 --grid 32 --backbone small \
    --axes dropout coarse_quantize gaussian_noise fps rotation_yaw rotation_so3 \
    --batch-size 8 --seeds 0 1 2 \
    --out "$ROBUST_JSON"

# 验收门控：clean acc >= 75%（与既有链同口径，仅记录）
CLEAN=$($PY -c "import json;print(json.load(open('$ROBUST_JSON'))['clean']['acc'])" 2>/dev/null || echo NA)
if [ "$CLEAN" = NA ]; then
  log "ALERT: 无法读取 clean acc（门控未定）"
elif $PY -c "exit(0 if float('$CLEAN') >= $GATE_CLEAN_ACC else 1)"; then
  log "GATE PASS: clean_acc=$CLEAN >= $GATE_CLEAN_ACC"
else
  log "GATE FAIL: clean_acc=$CLEAN < $GATE_CLEAN_ACC（按 spec 先查管线再谈结论）"
fi

# ---- d) TTA 评估（fp32；w300 与 flagship 两个 ckpt） --------------------------
if [ ! -f "$FLAGSHIP_CKPT" ]; then
  log "ALERT: flagship ckpt 不存在（$FLAGSHIP_CKPT），跳过 W4 并置失败"
  exit 1
fi
step W3_tta_w300 ops/W3_tta_w300.done \
  $PY experiments/eval_tta_sonn.py \
    --ckpt "$CKPT" \
    --data-pts data/scanobjectnn_test_points.npy \
    --data-lbl data/scanobjectnn_test_labels.npy \
    --num-classes 15 --voxel-mode gaussian --sigma 0.2 --grid 32 --backbone small \
    --batch-size 8 --lowpass 0.5 \
    --out "$TTA_W300_JSON"

step W4_tta_flagship ops/W4_tta_flagship.done \
  $PY experiments/eval_tta_sonn.py \
    --ckpt "$FLAGSHIP_CKPT" \
    --data-pts data/scanobjectnn_test_points.npy \
    --data-lbl data/scanobjectnn_test_labels.npy \
    --num-classes 15 --voxel-mode gaussian --sigma 0.2 --grid 32 --backbone small \
    --batch-size 8 --lowpass 0.5 \
    --out "$TTA_FLAGSHIP_JSON"

# ---- e) tar 备份 --------------------------------------------------------------
mkdir -p "$BACKUP_DIR"
step W5_backup ops/W5_backup.done \
  tar czf "$BACKUP_DIR/sonn_w300.tar.gz" \
    "checkpoints_${TAG}" "logs_${TAG}.txt" \
    ops/logs/W1_sonn_w300.out ops/logs/W2_w300_eval.out \
    "$ROBUST_JSON" "$TTA_W300_JSON" "$TTA_FLAGSHIP_JSON"

touch ops/all_w.done
log "=== W 阶段全链完成 ==="
