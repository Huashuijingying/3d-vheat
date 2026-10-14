#!/bin/bash
# RRS BN 重校准实验包装器：等蒸馏收尾（DQ_k3_refresh.done）→ SR 训练窗口内共卡执行
LOG=/srv/3dvheat-ext/ops/logs/chain_recal.log
PY=/home/zxy/anaconda3/envs/vHeat/bin/python
cd /srv/3dvheat-ext || exit 1
echo "[$(date '+%F %T')] [RC] 等待 DQ_k3_refresh.done ..." >> "$LOG"
while [ ! -f ops/DQ_k3_refresh.done ]; do sleep 300; done
sleep 900  # 让 SR 训练先完成显存分配
echo "[$(date '+%F %T')] [RC] 开始 BN 重校准（bs2 共卡）" >> "$LOG"
env -u PYTHONPATH $PY ops/recal_rrs_bn.py >> ops/logs/recal_rrs_bn.out 2>&1
echo "[$(date '+%F %T')] [RC] 重校准完成，开始对照评估（bs8）" >> "$LOG"
env -u PYTHONPATH $PY experiments/eval_robustness.py --ckpt checkpoints_sonn_rrs_200/best_model_recalbn.pth \
  --data-pts data/scanobjectnn_test_points.npy --data-lbl data/scanobjectnn_test_labels.npy \
  --num-classes 15 --voxel-mode gaussian --sigma 0.05 --grid 32 --backbone small \
  --axes dropout coarse_quantize gaussian_noise fps rotation_yaw rotation_so3 \
  --batch-size 8 --out experiments/results/scanobjectnn_robustness_rrs_recalbn.json \
  >> ops/logs/recal_rrs_eval.out 2>&1
echo "[$(date '+%F %T')] [RC] === 重校准实验完成 ===" >> "$LOG"
