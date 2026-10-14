#!/usr/bin/env bash
# Test-time DCT low-pass sweep on the sigma=0.1 baseline checkpoint (zero retrain).
# R=1.0 is the no-filter control.
set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
CKPT=${CKPT:-checkpoints_heatab_pilot_baseline_g16_tiny/best_model.pth}
RS=${RS:-"0.2 0.35 0.5 1.0"}
SUFFIX=${SUFFIX:-}
for R in $RS; do
  out="experiments/results/spectral_filter${SUFFIX}_R${R}.json"
  echo "=== [spectral-filter] R=$R -> $out"
  env -u PYTHONPATH "$PY" -m experiments.eval_robustness \
    --ckpt "$CKPT" --sigma 0.1 --grid 16 --backbone tiny \
    --axes outlier_replace gaussian_noise dropout coarse_quantize \
    --seeds 0 1 2 --batch-size 16 --field-lowpass "$R" \
    --out "$out" || echo "!!! R=$R FAILED (continuing)"
done
echo "=== spectral filter sweep done ($(date '+%F %T')) ==="
