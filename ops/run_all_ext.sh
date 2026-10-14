#!/usr/bin/env bash
# ============================================================================
# 3dvheat-ext 全自动主链（幂等，无人值守就绪）
#
#   a. ScanObjectNN 正式训练 100ep（32³/bs8/σ=0.05/small/seed0，协议对齐 e7）
#   b. ScanObjectNN 6 轴鲁棒评估 -> experiments/results/scanobjectnn_robustness.json
#   c. 备份：ScanObjectNN checkpoint + 结果 tar -> /srv/backup_3dvheat_ext/（文件名带日期）
#   d. ShapeNetPart 正式训练 100ep（bs8 按冒烟结论：峰值 4538MiB @ bs8/32³）
#   e. ShapeNetPart mIoU 评估   -> experiments/results/shapenetpart_miou.json
#   f. ShapeNet-C 生成（已生成则跳过）-> mCE 评估 -> experiments/results/shapenetc_mce.json
#   g. 终备份 tar + touch ops/all_ext.done
#
# 幂等：每步完成后在 $DONE_DIR/<step>.done 写标记，重跑自动跳过已完成步骤；
#        各步内部还检查最终产物（ckpt/json/备份），标记丢失而产物在时也不重算。
# 失败：某步失败 -> 写 $FAILED_DIR/<step>.failed 并中止主链（watchdog 见标记只告警
#        不重启，避免对确定性失败无限重启；人工排查后删除标记重跑即可续链）。
# 训练 bs = 评估 bs（协议铁律，docs/spec-ext-pipelines.md）。
#
# 用法：
#   正式：setsid nohup bash /srv/3dvheat-ext/ops/run_all_ext.sh >/dev/null 2>&1 &
#   冒烟：SMOKE=1 bash ops/run_all_ext.sh
#         （epochs 默认 1，产物/标记走独立 smoke 命名空间，不污染正式标记）
# 可用环境变量：
#   SMOKE=1        冒烟模式           EPOCHS_SONN  ScanObjectNN epochs（正式默认 100）
#   EPOCHS_SNP     ShapeNetPart epochs（正式默认 100）
#   SEED=0  BS=8   BACKUP_DIR=/srv/backup_3dvheat_ext
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."

PYTHON_BIN=${PYTHON_BIN:-/home/zxy/anaconda3/envs/vHeat/bin/python}
py() { env -u PYTHONPATH "$PYTHON_BIN" "$@"; }

SMOKE=${SMOKE:-0}
if [ "$SMOKE" = 1 ]; then
  DONE_DIR=ops/done_smoke; LOGDIR=ops/logs_smoke; FAILED_DIR=ops/failed_smoke
  FINAL_DONE=ops/all_ext_smoke.done
  EPOCHS_SONN=${EPOCHS_SONN:-1}; EPOCHS_SNP=${EPOCHS_SNP:-1}
  PFX=smoke_
else
  DONE_DIR=ops/done; LOGDIR=ops/logs; FAILED_DIR=ops/failed
  FINAL_DONE=ops/all_ext.done
  EPOCHS_SONN=${EPOCHS_SONN:-100}; EPOCHS_SNP=${EPOCHS_SNP:-100}
  PFX=""
fi
SEED=${SEED:-0}; BS=${BS:-8}
BACKUP_DIR=${BACKUP_DIR:-/srv/backup_3dvheat_ext}
DATE=$(date +%Y%m%d)

# ---- 产物路径 ---------------------------------------------------------------
TAG_SONN=sonn_pb_t50_rs_${EPOCHS_SONN}
CKPT_SONN=checkpoints_${TAG_SONN}/best_model.pth
LOG_SONN=logs_${TAG_SONN}.txt
ROB_JSON=experiments/results/${PFX}scanobjectnn_robustness.json
TAG_SNP=shapenetpart_${EPOCHS_SNP}
CKPT_SNP=checkpoints_${TAG_SNP}/best_model.pth
LOG_SNP=logs_${TAG_SNP}.txt
MIOU_JSON=experiments/results/${PFX}shapenetpart_miou.json
MCE_JSON=experiments/results/${PFX}shapenetc_mce.json
BACKUP_SONN=$BACKUP_DIR/${PFX}scanobjectnn_${TAG_SONN}_${DATE}.tar.gz
BACKUP_FINAL=$BACKUP_DIR/${PFX}shapenetpart_${TAG_SNP}_${DATE}.tar.gz

GATE_CLEAN_ACC=0.75      # 预注册门控：ScanObjectNN clean acc（spec-ext-pipelines.md）
GATE_INSTANCE_MIOU=0.75  # 预注册门控：ShapeNetPart instance mIoU

mkdir -p "$DONE_DIR" "$LOGDIR" "$FAILED_DIR" experiments/results "$BACKUP_DIR"

log() {
  local msg="[$(date '+%F %T')] [chain] $*"
  echo "$msg" >> "$LOGDIR/chain.log"
  echo "$msg" >> ops/status.log
  echo "$msg"
}

json_ok() { py -c "import json,sys;json.load(open(sys.argv[1]))" "$1" >/dev/null 2>&1; }

# run_step <名字> <步骤函数>：完成写 .done；失败写 .failed 并返回 1
run_step() {
  local name=$1 fn=$2
  if [ -f "$DONE_DIR/${name}.done" ]; then
    log "跳过 $name（.done 已存在）"; return 0
  fi
  if [ -f "$FAILED_DIR/${name}.failed" ]; then
    log "ALERT: $name 有失败标记（$FAILED_DIR/${name}.failed），需人工排查后清除再续链"
    return 1
  fi
  log "开始 $name"
  if "$fn" >"$LOGDIR/${name}.out" 2>&1; then
    touch "$DONE_DIR/${name}.done"
    log "完成 $name"
    return 0
  else
    local rc=$?
    touch "$FAILED_DIR/${name}.failed"
    log "ALERT: $name 失败 rc=$rc（日志 $LOGDIR/${name}.out，标记 $FAILED_DIR/${name}.failed）"
    return 1
  fi
}

# ---- 步骤函数 ----------------------------------------------------------------

step_sonn_train() {
  if [ -f "$CKPT_SONN" ]; then log "  产物已在（$CKPT_SONN），跳过训练"; return 0; fi
  py train_fields_scaled.py \
    --voxel_mode gaussian --sigma 0.05 --grid_size 32 --backbone small \
    --epochs "$EPOCHS_SONN" --batch_size "$BS" --seed "$SEED" --num_classes 15 \
    --train_points ./data/scanobjectnn_train_points.npy \
    --train_labels ./data/scanobjectnn_train_labels.npy \
    --test_points  ./data/scanobjectnn_test_points.npy \
    --test_labels  ./data/scanobjectnn_test_labels.npy \
    --tag "$TAG_SONN"
}

step_sonn_robustness() {
  if [ -f "$ROB_JSON" ] && json_ok "$ROB_JSON"; then
    log "  产物已在（$ROB_JSON），跳过评估"; return 0
  fi
  py experiments/eval_robustness.py \
    --ckpt "$CKPT_SONN" \
    --data-pts data/scanobjectnn_test_points.npy \
    --data-lbl data/scanobjectnn_test_labels.npy \
    --num-classes 15 \
    --voxel-mode gaussian --sigma 0.05 --grid 32 --backbone small \
    --axes dropout coarse_quantize gaussian_noise fps rotation_yaw rotation_so3 \
    --batch-size "$BS" \
    --out "$ROB_JSON"
}

step_backup_sonn() {
  if [ -f "$BACKUP_SONN" ]; then log "  备份已在（$BACKUP_SONN），跳过"; return 0; fi
  tar -czf "$BACKUP_SONN" "checkpoints_${TAG_SONN}" "$LOG_SONN" "$ROB_JSON" \
    "$LOGDIR/01_sonn_train.out" "$LOGDIR/02_sonn_robustness.out" 2>/dev/null
  [ -f "$BACKUP_SONN" ]
}

step_shapenetpart_train() {
  if [ -f "$CKPT_SNP" ]; then log "  产物已在（$CKPT_SNP），跳过训练"; return 0; fi
  py train_shapenetpart.py \
    --voxel_mode gaussian --sigma 0.05 --grid_size 32 --backbone small \
    --epochs "$EPOCHS_SNP" --batch_size "$BS" --seed "$SEED" \
    --tag "$TAG_SNP"
}

step_shapenetpart_miou() {
  if [ -f "$MIOU_JSON" ] && json_ok "$MIOU_JSON"; then
    log "  产物已在（$MIOU_JSON），跳过评估"; return 0
  fi
  py experiments/eval_shapenetpart.py \
    --ckpt "$CKPT_SNP" \
    --grid_size 32 --sigma 0.05 --backbone small --num_classes 50 \
    --batch_size "$BS" \
    --out "$MIOU_JSON"
}

# ShapeNet-C 数据完整性：index.json 在且 7 损坏 npz 全在且样本数 2874
shapenetc_data_ok() {
  [ -f data/shapenetc/index.json ] || return 1
  py - <<'PYEOF'
import json, os
d = json.load(open("data/shapenetc/index.json"))
ok = (len(d["corruptions"]) == 7 and d["num_samples"] == 2874 and d["num_points"] == 2048
      and all(os.path.exists(os.path.join("data/shapenetc", f)) for f in d["files"].values()))
raise SystemExit(0 if ok else 1)
PYEOF
}

step_shapenetc_mce() {
  if [ -f "$MCE_JSON" ] && json_ok "$MCE_JSON"; then
    log "  产物已在（$MCE_JSON），跳过评估"; return 0
  fi
  if shapenetc_data_ok; then
    log "  ShapeNet-C 数据已完整（data/shapenetc 7×5×2874），跳过生成"
  else
    log "  生成 ShapeNet-C 损坏数据（experiments/gen_shapenetc.py）"
    py experiments/gen_shapenetc.py || return $?
  fi
  py experiments/eval_shapenetc.py \
    --ckpt "$CKPT_SNP" \
    --grid_size 32 --sigma 0.05 --backbone small --num_classes 50 \
    --batch_size "$BS" \
    --out "$MCE_JSON"
}

step_backup_final() {
  if [ -f "$BACKUP_FINAL" ]; then log "  备份已在（$BACKUP_FINAL），跳过"; return 0; fi
  tar -czf "$BACKUP_FINAL" "checkpoints_${TAG_SNP}" "$LOG_SNP" "$MIOU_JSON" "$MCE_JSON" \
    data/shapenetc/index.json "$LOGDIR" 2>/dev/null
  [ -f "$BACKUP_FINAL" ]
}

# ---- 门控（预注册，非致命：记录结论供人工裁决，链继续出数） --------------------
gate_sonn() {
  if [ ! -f "$ROB_JSON" ] || ! json_ok "$ROB_JSON"; then
    log "GATE ALERT: 无法读取 $ROB_JSON，ScanObjectNN clean acc 门控未定"; return; fi
  local acc; acc=$(py -c "import json;print(json.load(open('$ROB_JSON'))['clean']['acc'])" 2>/dev/null || echo NA)
  if [ "$acc" = NA ]; then
    log "GATE ALERT: $ROB_JSON 缺 clean.acc，门控未定"
  elif py -c "exit(0 if float('$acc') >= $GATE_CLEAN_ACC else 1)"; then
    log "GATE PASS: ScanObjectNN clean_acc=$acc >= $GATE_CLEAN_ACC"
  else
    log "GATE FAIL: ScanObjectNN clean_acc=$acc < $GATE_CLEAN_ACC（spec：先修管线再谈结论）"
  fi
}

gate_shapenetpart() {
  if [ ! -f "$MIOU_JSON" ] || ! json_ok "$MIOU_JSON"; then
    log "GATE ALERT: 无法读取 $MIOU_JSON，instance mIoU 门控未定"; return; fi
  local m; m=$(py -c "import json;print(json.load(open('$MIOU_JSON'))['instance_miou'])" 2>/dev/null || echo NA)
  if [ "$m" = NA ]; then
    log "GATE ALERT: $MIOU_JSON 缺 instance_miou，门控未定"
  elif py -c "exit(0 if float('$m') >= $GATE_INSTANCE_MIOU else 1)"; then
    log "GATE PASS: ShapeNetPart instance_mIoU=$m >= $GATE_INSTANCE_MIOU"
  else
    log "GATE FAIL: ShapeNetPart instance_mIoU=$m < $GATE_INSTANCE_MIOU（spec：先修管线再谈结论）"
  fi
}

# ---- 主流程 ------------------------------------------------------------------

if [ -f "$FINAL_DONE" ]; then
  log "全链完成标记已存在（$FINAL_DONE），整链跳过"
  exit 0
fi
# 防双实例：flock 内核级锁（权威判据）。不用 pgrep 逐 PID 排除——命令替换/管道
# fork 出的子进程在 exec 前会瞬时继承父 cmdline（"bash ops/run_all_ext.sh"），
# 实测每次命中的都是不同瞬态 PID，无法可靠排除；flock 锁随进程死亡自动释放，
# watchdog 与人工同时触发也只有一个实例能进入主流程。
LOCKFILE=$PWD/ops/run_all_ext.lock
exec 9>"$LOCKFILE"
if ! flock -n 9; then
  log "已有主链实例在运行（持有锁 $LOCKFILE），本实例退出"
  exit 0
fi

log "=== 主链启动 mode=$SMOKE EPOCHS_SONN=$EPOCHS_SONN EPOCHS_SNP=$EPOCHS_SNP bs=$BS(训=评) seed=$SEED ==="
run_step 01_sonn_train         step_sonn_train         || exit 1
run_step 02_sonn_robustness    step_sonn_robustness    || exit 1
gate_sonn
run_step 03_backup_sonn        step_backup_sonn        || exit 1
run_step 04_shapenetpart_train step_shapenetpart_train || exit 1
run_step 05_shapenetpart_miou  step_shapenetpart_miou  || exit 1
gate_shapenetpart
run_step 06_shapenetc_mce      step_shapenetc_mce      || exit 1
run_step 07_backup_final       step_backup_final       || exit 1

touch "$FINAL_DONE"
log "=== 全链完成，写 $FINAL_DONE ==="
