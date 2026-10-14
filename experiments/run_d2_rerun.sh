#!/usr/bin/env bash
# D2 mechanism re-run with the corrected dct/idct + quantization spectra recheck.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
LOGDIR=experiments/results/heat_ablation_logs
if [ -f experiments/results/d2_mechanism.json ] && [ ! -f experiments/results/d2_mechanism_revbasis.json ]; then
  cp experiments/results/d2_mechanism.json experiments/results/d2_mechanism_revbasis.json
  echo "backed up old (reversed-basis) d2 result"
fi
env -u PYTHONPATH "$PY" -m experiments.spectral.mechanism_test > "$LOGDIR/d2_rerun.out" 2>&1
env -u PYTHONPATH "$PY" -m experiments.spectral.quantization_spectra_check > "$LOGDIR/quant_spectra.out" 2>&1
echo "=== D2 rerun + quant spectra done ($(date '+%F %T')) ==="
