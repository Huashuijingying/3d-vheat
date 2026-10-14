#!/usr/bin/env bash
# After the 32^3 pair + evals finish, run the morning queue (DCTAug suite + efficiency).
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -f "run_after_queue.sh" >/dev/null; do sleep 120; done
echo "[morning-chain] 32 pair finished $(date '+%F %T')"
bash experiments/run_dctaug_suite.sh
bash experiments/run_dctaug_suite_eval.sh 2>/dev/null || true
bash experiments/run_efficiency_matrix.sh
echo "[morning-chain] all done $(date '+%F %T')"
