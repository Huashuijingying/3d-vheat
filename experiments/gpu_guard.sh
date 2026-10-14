#!/usr/bin/env bash
# GPU OOM guard for the 32^3 paired runs.
#
# Policy: keep both trainings running; if free VRAM drops below LOW_MIB,
# SIGSTOP the "none" training (keeps heat going); resume it once free VRAM
# recovers above HIGH_MIB. Abnormal process death -> OOM_ALERT.txt.
# Normal completion is detected by the training log written at the end.
#
# Usage: PIDS="heat_pid none_pid" bash experiments/gpu_guard.sh
set -uo pipefail
cd "$(dirname "$0")/.."

LOG=${LOG:-experiments/results/heat_ablation_logs/gpu_guard.log}
ALERT=${ALERT:-experiments/results/heat_ablation_logs/OOM_ALERT.txt}
LOW_MIB=${LOW_MIB:-1500}
HIGH_MIB=${HIGH_MIB:-3000}
INTERVAL=${INTERVAL:-15}

read -r PID_HEAT PID_NONE <<<"${PIDS:-}"
if [ -z "${PID_HEAT:-}" ] || [ -z "${PID_NONE:-}" ]; then
  echo "[guard] PIDS=\"heat_pid none_pid\" required" >&2
  exit 2
fi

paused=0
heat_done=0
none_done=0
log() { echo "[guard $(date '+%F %T')] $*" >>"$LOG"; }
alive() { kill -0 "$1" 2>/dev/null; }
finished() { [ -f "logs_fields32_$1_100.txt" ]; }
alert() {
  { echo "time=$(date '+%F %T')"; echo "dead=$1 pid=$2 free=${3}MiB paused=$paused"; } >>"$ALERT"
}

log "started: heat=$PID_HEAT none=$PID_NONE low=${LOW_MIB}MiB high=${HIGH_MIB}MiB"
while true; do
  total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  free=$((total - used))

  if [ "$heat_done" = "0" ] && ! alive "$PID_HEAT"; then
    if finished heat; then
      heat_done=1
      log "heat finished normally"
    else
      log "ALERT: heat process $PID_HEAT died without log (free=${free}MiB)"
      alert heat "$PID_HEAT" "$free"
      if [ "$paused" = "1" ] && alive "$PID_NONE"; then
        kill -CONT "$PID_NONE" 2>/dev/null
        log "resumed none after heat death"
      fi
      exit 3
    fi
  fi
  if [ "$none_done" = "0" ] && ! alive "$PID_NONE"; then
    if finished none; then
      none_done=1
      log "none finished normally"
    else
      log "ALERT: none process $PID_NONE died without log (free=${free}MiB)"
      alert none "$PID_NONE" "$free"
      exit 3
    fi
  fi
  if [ "$heat_done" = "1" ] && [ "$none_done" = "1" ]; then
    log "both finished; guard exiting"
    exit 0
  fi

  if [ "$paused" = "0" ] && [ "$none_done" = "0" ] && [ "$free" -lt "$LOW_MIB" ]; then
    kill -STOP "$PID_NONE" 2>/dev/null
    paused=1
    log "free=${free}MiB < ${LOW_MIB}MiB -> SIGSTOP none ($PID_NONE)"
  elif [ "$paused" = "1" ] && [ "$free" -gt "$HIGH_MIB" ]; then
    kill -CONT "$PID_NONE" 2>/dev/null
    paused=0
    log "free=${free}MiB > ${HIGH_MIB}MiB -> SIGCONT none ($PID_NONE)"
  fi

  sleep "$INTERVAL"
done
