#!/usr/bin/env bash
# Wait for the night queue, then run the 32^3 heat-vs-none pair and evals.
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -f "run_night_queue.sh" >/dev/null; do sleep 60; done
echo "[after-queue] night queue finished $(date '+%F %T')"
bash experiments/run_32_pair.sh
bash experiments/eval_32_pair.sh
