#!/usr/bin/env bash
# P2 pilot: run the custom perturbation axes on the local sigma=0.05 checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/zxy/anaconda3/envs/vHeat/bin/python}
OUT=experiments/results/pilot_local_sigma005.json
$PY -m experiments.eval_robustness \
  --ckpt checkpoints_fields_gaussian/best_model.pth \
  --sigma 0.05 --grid 32 --backbone small \
  --axes gaussian_noise dropout coarse_quantize \
  --seeds 0 1 2 --limit 256 --batch-size 32 \
  --out "$OUT"
$PY - <<'EOF'
import json
p = "experiments/results/pilot_local_sigma005.json"
d = json.load(open(p))
print("clean_acc:", round(d["clean"]["acc"], 4))
for axis, levels in sorted(d["axes"].items()):
    for lv, rec in sorted(levels.items(), key=lambda kv: float(kv[0])):
        print(f"{axis:16s} level={lv:>6s} acc={rec['acc_mean']:.4f} +/- {rec['acc_std']:.4f}")
EOF
