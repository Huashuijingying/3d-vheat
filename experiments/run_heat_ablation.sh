#!/usr/bin/env bash
# E4 heat-diffusion ablation matrix.
#
# Usage:
#   PY=/path/to/python GRID=32 BACKBONE=small EPOCHS=200 SIGMA=0.2 BATCH=8 \
#     bash experiments/run_heat_ablation.sh [variant ...]
#
# Variants (E4 numbering from the spec):
#   baseline     heat kernel (default reference)
#   none         no diffusion (weight = 1)
#   fixed_heat   heat kernel without learnable temperature
#   ideal        hard low-pass (cutoff 0.5)
#   cosine       raised-cosine low-pass
#   steps2       two diffusion steps (squared decay)
#   aniso        learnable anisotropic diffusion
#   frozen_tau   freeze scalar decay temperature
#   tau_invert   inverted per-stage tau schedule
#   static_alpha free elementwise gate (no dynamic alpha)
#
# Paper protocol: GRID=32 BACKBONE=small EPOCHS=200 SIGMA=0.2 BATCH=200.
# Local RTX 4070 16GB: use BATCH=16 or 32 (200 will OOM).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
GRID=${GRID:-32}
BACKBONE=${BACKBONE:-small}
EPOCHS=${EPOCHS:-200}
SIGMA=${SIGMA:-0.2}
BATCH=${BATCH:-32}
LOGDIR=${LOGDIR:-experiments/results/heat_ablation_logs}
TAGPREFIX=${TAGPREFIX:-heatab}
mkdir -p "$LOGDIR"

variant_flags() {
  case "$1" in
    baseline)    echo "" ;;
    none)        echo "--diffusion none" ;;
    fixed_heat)  echo "--diffusion fixed_heat" ;;
    ideal)       echo "--diffusion ideal" ;;
    cosine)      echo "--diffusion cosine" ;;
    steps2)      echo "--diffusion-steps 2" ;;
    aniso)       echo "--anisotropic" ;;
    frozen_tau)  echo "--freeze-decay-temp" ;;
    tau_invert)  echo "--tau-invert" ;;
    static_alpha) echo "--static-alpha" ;;
    sharp050)    echo "--diffusion-sharpness 0.5" ;;
    sharp200)    echo "--diffusion-sharpness 2.0" ;;
    sharp400)    echo "--diffusion-sharpness 4.0" ;;
    *) echo "unknown variant: $1" >&2; exit 2 ;;
  esac
}

ALL_VARIANTS=(baseline none fixed_heat ideal cosine steps2 aniso frozen_tau tau_invert static_alpha sharp050 sharp200 sharp400)
SELECTED=("$@")
if [ ${#SELECTED[@]} -eq 0 ]; then SELECTED=("${ALL_VARIANTS[@]}"); fi

for v in "${SELECTED[@]}"; do
  flags=$(variant_flags "$v")
  tag="${TAGPREFIX}_${v}_g${GRID}_${BACKBONE}"
  echo "=== [$v] flags: ${flags:-<defaults>} tag: $tag"
  # shellcheck disable=SC2086
  $PY train_fields_scaled.py \
    --voxel_mode gaussian --sigma "$SIGMA" \
    --grid_size "$GRID" --backbone "$BACKBONE" \
    --epochs "$EPOCHS" --batch_size "$BATCH" \
    --tag "$tag" $flags \
    2>&1 | tee "$LOGDIR/${v}.log"
done

echo
echo "=== Summary ($(date '+%F %T')) ==="
for f in "$LOGDIR"/*.log; do
  [ -e "$f" ] || continue
  best=$(grep -o 'Best: [0-9.]*%' "$f" | tail -1 || true)
  params=$(grep -o 'Params: [0-9,]*' "$f" | tail -1 || true)
  printf '%-14s %-16s %s\n' "$(basename "$f" .log)" "$best" "$params"
done
