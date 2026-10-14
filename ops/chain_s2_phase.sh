#!/usr/bin/env bash
# S2 阶段: 两阶段 refine 训练 (等 W 链完成后自动接力)
set -u
cd /srv/3dvheat-ext
LOG=ops/logs/chain_s2.log
PY=/home/zxy/anaconda3/envs/vHeat/bin/python
echo "[$(date '+%F %T')] [S2] 启动，等待 ops/all_w.done ..."
while [ ! -f ops/all_w.done ]; do sleep 300; done
echo "[$(date '+%F %T')] [S2] W 链完成，开始两阶段 refine 训练" >> "$LOG"
step () { local name=$1 done=$2; shift 2
  if [ -f "$done" ]; then echo "[$(date '+%F %T')] [S2] 跳过 $name (done)" >> "$LOG"; return 0; fi
  echo "[$(date '+%F %T')] [S2] 开始 $name" >> "$LOG"
  "$@" >> "ops/logs/${name}.out" 2>&1
  if [ $? -ne 0 ]; then echo "[$(date '+%F %T')] [S2] FAIL $name" >> "$LOG"; exit 1; fi
  touch "$done"; echo "[$(date '+%F %T')] [S2] 完成 $name" >> "$LOG"
}
step S2_v21_train ops/S2_v21_train.done \
  $PY train_shapenetpart.py --voxel_mode gaussian --sigma 0.05 --grid_size 32 \
    --backbone small --epochs 100 --batch_size 8 --seed 0 --no-amp --head-v2 \
    --two-stage checkpoints_shapenetpart_200/best_model.pth --boundary-lambda 3 \
    --tag shapenetpart_v21
step S2_v21_eval ops/S2_v21_eval.done \
  $PY experiments/eval_shapenetpart.py --ckpt checkpoints_shapenetpart_v21/best_model.pth \
    --grid_size 32 --sigma 0.05 --backbone small --num_classes 50 --batch_size 8 \
    --out experiments/results/shapenetpart_miou_v21.json
step S2_backup ops/S2_backup.done \
  tar czf /srv/backup_3dvheat_ext/shapenetpart_v21_$(date +%Y%m%d_%H%M).tar.gz \
    checkpoints_shapenetpart_v21 logs_shapenetpart_v21.txt experiments/results/shapenetpart_miou_v21.json
touch ops/all_s2.done
echo "[$(date '+%F %T')] [S2] === S2 阶段完成 ===" >> "$LOG"
