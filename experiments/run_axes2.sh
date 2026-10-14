#!/usr/bin/env bash
# T4/A2: add the second perturbation-axis batch (outlier_replace, rotation_yaw,
# rotation_so3) to the 7 pilot checkpoints. Params match e4_final: sigma=0.1,
# grid 16, tiny backbone, seeds 0 1 2, batch size 16.
set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
VARIANTS=(baseline none ideal steps2 sharp050 sharp200 sharp400)

for v in "${VARIANTS[@]}"; do
  ckpt="checkpoints_heatab_pilot_${v}_g16_tiny/best_model.pth"
  out="experiments/results/e4_axes2_${v}.json"
  echo "=== [axes2] $v -> $out"
  env -u PYTHONPATH "$PY" -m experiments.eval_robustness \
    --ckpt "$ckpt" --sigma 0.1 --grid 16 --backbone tiny \
    --axes outlier_replace rotation_yaw rotation_so3 \
    --seeds 0 1 2 --batch-size 16 \
    --out "$out" || echo "!!! [axes2] $v FAILED (continuing)"
done
echo "=== axes2 done ($(date '+%F %T')) ==="
