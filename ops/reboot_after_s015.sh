#!/bin/bash
# σ0.15 臂（train_fields_scaled.py）结束后自动重启：修复 595 驱动 userland/kernel mismatch
# 重启后续链由 crontab @reboot 行负责（幂等，从 s015_eval 继续）
LOG=/srv/3dvheat-ext/ops/logs/reboot_watcher.log
echo "[$(date '+%F %T')] watcher started, waiting for train_fields_scaled to exit" >> "$LOG"
while pgrep -f '[t]rain_fields_scaled' > /dev/null; do sleep 300; done
echo "[$(date '+%F %T')] training exited; waiting 300s for chain eval step to fail out" >> "$LOG"
sleep 300
pkill -f '[r]un_r2v2_phase' 2>/dev/null
sleep 5
echo "[$(date '+%F %T')] rebooting now to align nvidia driver 595.91.07(kernel) -> 595.99.02(userland)" >> "$LOG"
/sbin/reboot
