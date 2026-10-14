#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -f "[r]un_dctaug_ablation.sh" >/dev/null; do sleep 60; done
echo "[d2-chain] ablation finished $(date '+%F %T')"
bash experiments/run_d2_rerun.sh
