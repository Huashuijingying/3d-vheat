#!/usr/bin/env bash
# Wait for the DCTAug ablation (train+eval) to finish, then run the IAK pilot.
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -f "run_dctaug_ablation.sh" >/dev/null; do sleep 60; done
echo "[iak-chain] ablation finished $(date '+%F %T')"
bash experiments/run_iak_pilot.sh
