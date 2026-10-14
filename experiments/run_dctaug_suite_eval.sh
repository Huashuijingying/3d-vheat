#!/usr/bin/env bash
# Robustness eval for DCTAug follow-ups: baseline control seeds s1/s2 and
# DCTAug sigma=0.2 seeds. Max 3 concurrent evals to keep VRAM bounded.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
LOGDIR=experiments/results/heat_ablation_logs

eval_one() {
  name=$1; ckpt=$2; out=$3; mode=$4; sigma=$5
  flags=""
  case "$mode" in
    dctaug) flags="--dct-augment" ;;
    heat) flags="" ;;
  esac
  # shellcheck disable=SC2086
  env -u PYTHONPATH "$PY" -m experiments.eval_robustness \
    --ckpt "$ckpt" --sigma "$sigma" --grid 16 --backbone tiny $flags \
    --axes dropout coarse_quantize gaussian_noise fps \
    --seeds 0 1 2 --batch-size 16 \
    --out "$out" > "$LOGDIR/eval_${name}.out" 2>&1
}
export -f eval_one
export PY LOGDIR

printf '%s\n' \
  "baseline_s1 checkpoints_heatab_pilot_baseline_g16_tiny_s1/best_model.pth experiments/results/e5_baseline_s1.json heat 0.1" \
  "baseline_s2 checkpoints_heatab_pilot_baseline_g16_tiny_s2/best_model.pth experiments/results/e5_baseline_s2.json heat 0.1" \
  "dctaug_s02_s0 checkpoints_heatab_dctaug_s02_s0/best_model.pth experiments/results/e5_dctaug_s02_s0.json dctaug 0.2" \
  "dctaug_s02_s1 checkpoints_heatab_dctaug_s02_s1/best_model.pth experiments/results/e5_dctaug_s02_s1.json dctaug 0.2" \
  "dctaug_s02_s2 checkpoints_heatab_dctaug_s02_s2/best_model.pth experiments/results/e5_dctaug_s02_s2.json dctaug 0.2" \
  | xargs -P 3 -n 5 bash -c 'eval_one "$@"' _

echo "=== dctaug suite evals done ($(date '+%F %T')) ==="
