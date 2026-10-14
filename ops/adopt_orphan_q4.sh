#!/bin/bash
# 接盘孤儿 Q4 训练：训练退出后 touch .done 并拉起扩展队列（幂等续跑）
LOG=/srv/3dvheat-ext/ops/logs/chain_ext_queue.log
echo "[$(date '+%F %T')] [EQ] watcher: 等待孤儿 Q4 训练退出" >> "$LOG"
while pgrep -f '[t]rain_fields_scaled' >/dev/null; do sleep 120; done
sleep 30
echo "[$(date '+%F %T')] [EQ] watcher: Q4 训练已退出，标记 done 并拉起队列" >> "$LOG"
touch /srv/3dvheat-ext/ops/Q4_sonn_polish.done
cd /srv/3dvheat-ext || exit 1
setsid nohup bash ops/run_ext_queue.sh >/dev/null 2>&1 &
echo "[$(date '+%F %T')] [EQ] watcher: 队列已重新拉起" >> "$LOG"
