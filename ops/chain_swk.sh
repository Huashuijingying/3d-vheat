#!/usr/bin/env bash
# ============================================================================
# SWK 总装链（幂等，无人值守就绪）：顺序接力 S -> W -> K 三个阶段链
#
#   bash ops/chain_s_phase.sh && bash ops/chain_w_phase.sh && bash ops/chain_k_phase.sh
#
#   S: 等 ops/all_r.done（R 链在跑时原地轮询，不占 GPU）-> head-v2 300ep 重训+评估+备份
#   W: SONN 冲刺臂 300ep+EMA+DCTAug+σ0.2 + 鲁棒性/TTA 评估 + 备份 -> ops/all_w.done
#   K: k3_matrix 三任务×三柱汇总 + 备份 -> ops/all_k.done（全链终点标记）
#
# 总日志: ops/logs/chain_swk.log（本链编排事件；子链细节见 chain_s/w/k.log 与
#         ops/logs/<step>.out；启动时控制台输出也追加到总日志）
# 幂等:   子链自带 .done 跳过/K 链互斥锁；本链互斥锁 ops/chain_swk.lock（存活实例
#         在跑则直接退出，死 pid 残留自动清理），重复启动/watchdog 重挂均安全。
# 防孤儿: 每个子链启动前检测同名子链是否已有实例在跑（如父链被杀后的孤儿），
#         有则等待其结束后再接力（子链无自锁，防双实例双占 GPU）。
# 失败:   && 语义——某子链失败即中止，后续子链不再执行；写
#         ops/failed/chain_swk_<s|w|k>.failed（watchdog 见标记只告警不重挂，防对
#         确定性失败无限重启）；子链成功后自动清除同名标记。人工排查后 rm 标记，
#         下一轮 watchdog 自动重挂续链。
# 互斥提示: 本链启动后请勿再单独 setsid 子链（子链无自锁，双实例会双占 GPU）。
#
# 用法（R 链在跑时挂上即可，本链原地等待，不占 GPU）：
#   setsid nohup bash /srv/3dvheat-ext/ops/chain_swk.sh >> ops/logs/chain_swk.log 2>&1 < /dev/null &
#   watchdog 每 30 分钟监护：死亡自动重挂（见 ops/watchdog.sh 的 SWK 块）。
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."

LOG=ops/logs/chain_swk.log
LOCK=ops/chain_swk.lock
FAILED_DIR=ops/failed
WAIT_INTERVAL=${SWK_WAIT_INTERVAL:-300}

mkdir -p ops/logs "$FAILED_DIR"

log() { echo "[$(date '+%F %T')] [SWK] $*" >> "$LOG"; }

# ---- 互斥锁：已有存活实例则退出（幂等）；死 pid 残留自动清理 ------------------
if [ -f "$LOCK" ]; then
  OLD_PID=$(cat "$LOCK" 2>/dev/null || true)
  if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
    log "另一实例 pid=$OLD_PID 运行中，退出（幂等）"
    exit 0
  fi
  log "清理残留锁（pid=$OLD_PID 已不存在）"
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

run_phase () { # $1=子链脚本 $2=失败标记后缀 $3=描述
  local script=$1 suffix=$2 desc=$3 rc=0 name pat
  name="ops/$(basename "$script")"            # 展示用：ops/chain_s_phase.sh
  pat="ops/$(basename "$script" .sh)\\.sh"    # pgrep 模式：ops/chain_s_phase\.sh（转义点号）
  # 防孤儿双跑：同名子链已有实例（父链被杀后的孤儿/外部实例）则等待其结束
  while pgrep -f "$pat" >/dev/null; do
    log "$desc 检测到 $name 已有实例在跑，等待其结束（每 ${WAIT_INTERVAL}s 轮询）..."
    sleep "$WAIT_INTERVAL"
  done
  log "启动 $desc（bash $script）"
  bash "$script"
  rc=$?
  if [ "$rc" -eq 0 ]; then
    rm -f "$FAILED_DIR/chain_swk_${suffix}.failed"
    log "$desc 完成"
  else
    touch "$FAILED_DIR/chain_swk_${suffix}.failed"
    log "ALERT: $desc 失败 rc=$rc，SWK 中止，后续子链不再执行（&& 语义）"
    log "ALERT: 失败标记 $FAILED_DIR/chain_swk_${suffix}.failed 已写，watchdog 只告警不重挂；人工排查后 rm 该标记，等下一轮 watchdog 重挂续链"
  fi
  return "$rc"
}

log "=== SWK 总装链启动 pid=$$：S -> W -> K 顺序接力 ==="

run_phase ops/chain_s_phase.sh s "S 阶段链（内部先等 ops/all_r.done，R 链完成后才占 GPU）" || exit "$?"
run_phase ops/chain_w_phase.sh w "W 阶段链（SONN 300ep 冲刺 + 鲁棒性/TTA 评估）"      || exit "$?"
run_phase ops/chain_k_phase.sh k "K 阶段链（k3_matrix 汇总 + 备份）"                 || exit "$?"

log "=== SWK 总装链全部完成：S/W/K 三链 OK，ops/all_k.done 已写 ==="
