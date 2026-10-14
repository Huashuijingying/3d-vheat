#!/usr/bin/env bash
# ============================================================================
# K 阶段链（幂等）：等 W 链收尾 -> 生成 K3 汇总矩阵 -> 备份
#
#   a. 等待 ops/all_w.done（每 K_WAIT_INTERVAL 秒轮询，默认 300s，带心跳日志）
#   b. 跑 experiments/report/k3_matrix.py
#      -> experiments/results/k3_matrix.json + k3_matrix.md
#         （读各链 json：缺失的自动标 pending，不阻塞）
#   c. 校验产物非空 -> 写 ops/K1_matrix.done
#   d. tar 备份两份产物到 /srv/backup_3dvheat_ext/（按日期幂等，当日已有则跳过）
#   e. touch ops/all_k.done
#
# 幂等：K1_matrix.done 与两份产物同时在 -> 直接退出；备份按日期去重。
# 互斥：ops/chain_k.lock 记 pid，已有存活实例则退出（崩溃残留的死 pid 不阻塞）。
# 纯 CPU，不占 GPU，不影响 R 链训练。
#
# 用法（先写好，等 all_w.done 出现后启动；重复启动安全）：
#   setsid nohup bash /srv/3dvheat-ext/ops/chain_k_phase.sh >/dev/null 2>&1 &
#   日志: ops/logs/chain_k.log
# ============================================================================
set -u
cd "$(dirname "$0")/.."

LOG=ops/logs/chain_k.log
DONE_MARK=ops/K1_matrix.done
LOCK=ops/chain_k.lock
FINAL_DONE=ops/all_k.done
WAIT_MARK=ops/all_w.done
PY=/home/zxy/anaconda3/envs/vHeat/bin/python
BACKUP_DIR=${BACKUP_DIR:-/srv/backup_3dvheat_ext}
WAIT_INTERVAL=${K_WAIT_INTERVAL:-300}
OUT_JSON=experiments/results/k3_matrix.json
OUT_MD=experiments/results/k3_matrix.md

mkdir -p ops/logs

log() { echo "[$(date '+%F %T')] [K] $*" >> "$LOG"; }

# ---- 0) 幂等：已完成直接退出 ------------------------------------------------
if [ -f "$DONE_MARK" ] && [ -s "$OUT_JSON" ] && [ -s "$OUT_MD" ]; then
  log "跳过：$DONE_MARK 与产物均已存在（幂等）"
  touch "$FINAL_DONE"
  exit 0
fi

# ---- 1) 互斥：另一实例在跑则退出 --------------------------------------------
if [ -f "$LOCK" ]; then
  OLD_PID=$(cat "$LOCK" 2>/dev/null || true)
  if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
    log "另一实例 pid=$OLD_PID 运行中，退出"
    exit 0
  fi
  log "清理残留锁（pid=$OLD_PID 已不存在）"
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

# ---- 2) 等 W 链完成 ----------------------------------------------------------
if [ ! -f "$WAIT_MARK" ]; then
  log "等待 $WAIT_MARK（每 ${WAIT_INTERVAL}s 轮询，心跳见下）..."
  while [ ! -f "$WAIT_MARK" ]; do
    sleep "$WAIT_INTERVAL"
    log "心跳：仍在等待 $WAIT_MARK"
  done
fi
log "检测到 $WAIT_MARK，开始汇总"

# ---- 3) 生成 K3 矩阵 --------------------------------------------------------
log "开始 k3_matrix.py"
if ! env -u PYTHONPATH "$PY" experiments/report/k3_matrix.py \
      --results-dir experiments/results \
      --out-json "$OUT_JSON" --out-md "$OUT_MD" \
      >> ops/logs/k1_matrix.out 2>&1; then
  rc=$?
  log "FAIL k3_matrix.py rc=$rc（详见 ops/logs/k1_matrix.out）"
  exit "$rc"
fi
log "k3_matrix.py 完成"

# ---- 4) 产物校验 + 标记 ------------------------------------------------------
for f in "$OUT_JSON" "$OUT_MD"; do
  if [ ! -s "$f" ]; then
    log "FAIL 产物缺失或为空: $f"
    exit 1
  fi
done
touch "$DONE_MARK"
log "写 $DONE_MARK"

# ---- 5) 备份（按日期幂等）----------------------------------------------------
STAMP=$(date +%Y%m%d)
TAR="$BACKUP_DIR/k3_matrix_${STAMP}.tar.gz"
mkdir -p "$BACKUP_DIR"
if [ -f "$TAR" ]; then
  log "当日备份已存在，跳过: $TAR"
else
  if tar czf "$TAR" "$OUT_JSON" "$OUT_MD" 2>>"$LOG"; then
    log "备份完成: $TAR"
  else
    log "FAIL 备份 $TAR"
    exit 1
  fi
fi

touch "$FINAL_DONE"
log "=== K 阶段链完成，写 $FINAL_DONE ==="
