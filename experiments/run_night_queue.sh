#!/usr/bin/env bash
# Sequential GPU stages, each internally 3-way parallel at most.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=experiments/results/heat_ablation_logs
echo "[queue] start $(date '+%F %T')"
bash experiments/run_t3_eval.sh
echo "[queue] t3 done $(date '+%F %T')"
bash experiments/run_dctaug.sh
echo "[queue] dctaug done $(date '+%F %T')"
bash experiments/run_dctaug_evals.sh
echo "[queue] dctaug evals done $(date '+%F %T')"
bash experiments/run_d4.sh
echo "[queue] all done $(date '+%F %T')"
