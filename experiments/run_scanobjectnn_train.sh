#!/usr/bin/env bash
# ScanObjectNN (PB_T50_RS, 15 类) 正式训练 + 评估链（幂等，setsid 就绪）。
# 协议对齐 e7：32³ / gaussian / σ=0.05 / small / bs8 / 100ep / seed0；训练 bs = 评估 bs = 8。
# 幂等：任一阶段产出已存在则跳过该阶段；整链完成后写 .done 标记。
# 用法：setsid nohup bash experiments/run_scanobjectnn_train.sh >/dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
TAG=sonn_pb_t50_rs_100
CKPT=checkpoints_${TAG}/best_model.pth
LOGDIR=experiments/results/scanobjectnn_logs
OUT_JSON=experiments/results/scanobjectnn_pb_t50_rs_robustness.json
DONE=${LOGDIR}/${TAG}.done
STATUS=${LOGDIR}/${TAG}.status.log
BACKUP_DIR=${BACKUP_DIR:-/srv/backup_3dvheat_ext}
GATE_CLEAN_ACC=0.75   # 预注册验收门控（spec-ext-pipelines.md）

mkdir -p "$LOGDIR"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$STATUS"; }

if [ -f "$DONE" ]; then
  log "完成标记已存在（$DONE），整链跳过"
  exit 0
fi

# --- 1) 训练（100ep，仅换数据路径，其余与 e7 完全一致） -----------------------
if [ -f "$CKPT" ]; then
  log "发现已有 checkpoint（$CKPT），跳过训练"
else
  log "开始训练 $TAG（100ep / bs8 / 32³ / σ=0.05 / small / seed0 / 15类）"
  "$PY" train_fields_scaled.py \
    --voxel_mode gaussian --sigma 0.05 --grid_size 32 --backbone small \
    --epochs 100 --batch_size 8 --seed 0 --num_classes 15 \
    --train_points ./data/scanobjectnn_train_points.npy \
    --train_labels ./data/scanobjectnn_train_labels.npy \
    --test_points  ./data/scanobjectnn_test_points.npy \
    --test_labels  ./data/scanobjectnn_test_labels.npy \
    --tag "$TAG" > "$LOGDIR/${TAG}.out" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    log "ALERT: 训练失败 rc=$rc（详见 $LOGDIR/${TAG}.out）"
    exit $rc
  fi
  log "训练完成"
fi

# --- 2) 评估：6 轴鲁棒性（bs=8 与训练一致；seeds 0/1/2 走默认） ---------------
if [ -f "$OUT_JSON" ]; then
  log "评估结果已存在（$OUT_JSON），跳过评估"
else
  log "开始 6 轴鲁棒性评估（bs=8）"
  "$PY" experiments/eval_robustness.py \
    --ckpt "$CKPT" \
    --data-pts data/scanobjectnn_test_points.npy \
    --data-lbl data/scanobjectnn_test_labels.npy \
    --num-classes 15 \
    --voxel-mode gaussian --sigma 0.05 --grid 32 --backbone small \
    --axes dropout coarse_quantize gaussian_noise fps rotation_yaw rotation_so3 \
    --batch-size 8 \
    --out "$OUT_JSON" > "$LOGDIR/${TAG}_eval.out" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    log "ALERT: 评估失败 rc=$rc（详见 $LOGDIR/${TAG}_eval.out）"
    exit $rc
  fi
  log "评估完成 -> $OUT_JSON"
fi

# --- 3) 验收门控：clean acc >= 75%（预注册） ----------------------------------
CLEAN=$("$PY" -c "import json;print(json.load(open('$OUT_JSON'))['clean']['acc'])" 2>/dev/null || echo NA)
if [ "$CLEAN" = NA ]; then
  log "ALERT: 无法读取 clean acc（门控未定）"
elif "$PY" -c "exit(0 if float('$CLEAN') >= $GATE_CLEAN_ACC else 1)"; then
  log "GATE PASS: clean_acc=$CLEAN >= $GATE_CLEAN_ACC"
else
  log "GATE FAIL: clean_acc=$CLEAN < $GATE_CLEAN_ACC（按 spec 先查管线再谈结论）"
fi

# --- 4) tar 备份 ---------------------------------------------------------------
mkdir -p "$BACKUP_DIR"
if [ -f "$BACKUP_DIR/${TAG}.tar.gz" ]; then
  log "备份已存在（$BACKUP_DIR/${TAG}.tar.gz），跳过"
else
  tar -czf "$BACKUP_DIR/${TAG}.tar.gz" "checkpoints_${TAG}" logs_${TAG}.txt \
    "$LOGDIR/${TAG}.out" "$STATUS" 2>/dev/null
  log "已备份 -> $BACKUP_DIR/${TAG}.tar.gz"
fi

touch "$DONE"
log "链路完成，写标记 $DONE"
echo "=== ScanObjectNN 链完成 ($(date '+%F %T')) ==="
