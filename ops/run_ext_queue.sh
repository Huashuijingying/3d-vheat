#!/usr/bin/env bash
# ============================================================
# 3dvheat-ext · R2v2 后扩展队列 v2（幂等）
# 变更：补跑步骤（base ShapeNet-C + RRS fp32）从 R2v2 链挪入本队列
#   （10-11 夜发现 @reboot fixer 因 crontab % 截断未生效）
# 顺序：等 all_r2v2.done → 基线ShapeNet-C → 快赢四件(SNP v2鲁棒表/
#   SNP TTA/Soup/Polish) → cutmix → RRS fp32(链尾大头) → K 矩阵刷新
# ============================================================
set -u
cd /srv/3dvheat-ext
LOG=ops/logs/chain_ext_queue.log
PY=/home/zxy/anaconda3/envs/vHeat/bin/python
mkdir -p ops/logs
export CUDA_VISIBLE_DEVICES=0

if [ ! -f ops/all_r2v2.done ]; then
  echo "[$(date '+%F %T')] [EQ] 等待 all_r2v2.done ..." >> "$LOG"
  while [ ! -f ops/all_r2v2.done ]; do sleep 300; done
fi
echo "[$(date '+%F %T')] [EQ] all_r2v2.done 已出现，扩展队列开跑" >> "$LOG"

step () { local name=$1 done=$2; shift 2
  if [ -f "$done" ]; then echo "[$(date '+%F %T')] [EQ] 跳过 $name (done)" >> "$LOG"; return 0; fi
  echo "[$(date '+%F %T')] [EQ] 开始 $name" >> "$LOG"
  "$@" >> "ops/logs/${name}.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "[$(date '+%F %T')] [EQ] FAIL $name rc=$rc" >> "$LOG"
    grep -m1 -B2 'CUDA out of memory' "ops/logs/${name}.out" >> "$LOG" 2>/dev/null
    exit $rc
  fi
  touch "$done"; echo "[$(date '+%F %T')] [EQ] 完成 $name" >> "$LOG"
}

EVAL_SONN () { # $1=ckpt $2=sigma $3=out
  $PY experiments/eval_robustness.py --ckpt "$1" \
    --data-pts data/scanobjectnn_test_points.npy --data-lbl data/scanobjectnn_test_labels.npy \
    --num-classes 15 --voxel-mode gaussian --sigma "$2" --grid 32 --backbone small \
    --axes dropout coarse_quantize gaussian_noise fps rotation_yaw rotation_so3 \
    --batch-size 8 --out "$3"
}

SONN_ARGS="--voxel_mode gaussian --grid_size 32 --backbone small --num_classes 15 \
  --train_points data/scanobjectnn_train_points.npy --train_labels data/scanobjectnn_train_labels.npy \
  --test_points data/scanobjectnn_test_points.npy --test_labels data/scanobjectnn_test_labels.npy"

# ---- Q0: 基线 ShapeNet-C 补跑（SNP 柱1/柱2 的 Δ 分母，~16min）----
step Q0_snp_base_shc ops/Q0_snp_base_shc.done \
  $PY experiments/eval_shapenetc.py --ckpt checkpoints_shapenetpart_200/best_model.pth \
    --grid_size 32 --sigma 0.05 --backbone small --num_classes 50 --batch_size 8 \
    --out experiments/results/shapenetc_base.json

# ---- Q1: SNP head-v2 的 ShapeNet-C 鲁棒表（K 矩阵旗舰行鲁棒半边）----
step Q1_snp_v2_shc ops/Q1_snp_v2_shc.done \
  $PY experiments/eval_shapenetc.py --ckpt checkpoints_shapenetpart_v2/best_model.pth \
    --grid_size 32 --sigma 0.05 --backbone small --num_classes 50 --batch_size 8 \
    --out experiments/results/shapenetc_v2.json

# ---- Q2: SNP 频谱 TTA（柱3 pending 格）----
step Q2_snp_tta ops/Q2_snp_tta.done \
  $PY experiments/eval_tta_shapenetpart.py --ckpt checkpoints_shapenetpart_200/best_model.pth \
    --batch_size 8 --lowpass-r 0.3 --out experiments/results/shapenetpart_tta.json

# ---- Q3: Model Soup（4 成员权重平均，零训练）----
step Q3_sonn_soup ops/Q3_sonn_soup.done \
  $PY experiments/make_soup.py \
    --ckpts checkpoints_sonn_pb_t50_rs_100/best_model.pth \
            checkpoints_sonn_pb_t50_rs_s02_200/best_model.pth \
            checkpoints_sonn_pb_t50_rs_flagship_200/best_model.pth \
            checkpoints_sonn_w300/best_model.pth \
    --out checkpoints_sonn_soup/best_model.pth
step Q3b_sonn_soup_eval ops/Q3b_sonn_soup_eval.done \
  EVAL_SONN checkpoints_sonn_soup/best_model.pth 0.05 experiments/results/scanobjectnn_robustness_soup.json
step Q3s_sonn_soup2 ops/Q3s_sonn_soup2.done \
  $PY experiments/make_soup.py \
    --ckpts checkpoints_sonn_dctweak_s015_200/best_model.pth \
            checkpoints_sonn_dctweak_ema_200/best_model_ema.pth \
    --out checkpoints_sonn_soup2/best_model.pth
step Q3s_sonn_soup2_eval ops/Q3s_sonn_soup2_eval.done \
  EVAL_SONN checkpoints_sonn_soup2/best_model.pth 0.05 experiments/results/scanobjectnn_robustness_soup2.json

# ---- Q3t: self-soup（EMA 臂两套权重自平均，纯评估）----
step Q3t_selfsoup ops/Q3t_selfsoup.done \
  $PY experiments/make_soup.py \
    --ckpts checkpoints_sonn_dctweak_ema_200/best_model.pth \
            checkpoints_sonn_dctweak_ema_200/best_model_ema.pth \
    --out checkpoints_sonn_selfsoup/best_model.pth
step Q3t_selfsoup_eval ops/Q3t_selfsoup_eval.done \
  EVAL_SONN checkpoints_sonn_selfsoup/best_model.pth 0.05 experiments/results/scanobjectnn_robustness_selfsoup.json

# ---- Q4: Clean Polish（旗舰 ckpt 低 lr 干净回炉 15ep）----
step Q4_sonn_polish ops/Q4_sonn_polish.done \
  $PY train_fields_scaled.py $SONN_ARGS --sigma 0.05 --epochs 15 --batch_size 8 --seed 0 \
    --lr 5e-5 --init-from checkpoints_sonn_pb_t50_rs_flagship_200/best_model.pth \
    --tag sonn_polish_flag_15
step Q4b_sonn_polish_eval ops/Q4b_sonn_polish_eval.done \
  EVAL_SONN checkpoints_sonn_polish_flag_15/best_model.pth 0.05 experiments/results/scanobjectnn_robustness_polish.json

# ---- Q5: SONN PointCutMix-R 对照臂 ----
step Q5_sonn_cutmix ops/Q5_sonn_cutmix.done \
  $PY train_fields_scaled.py $SONN_ARGS --sigma 0.05 --epochs 200 --batch_size 8 --seed 0 \
    --cutmix --tag sonn_cutmix_200
step Q5b_sonn_cutmix_eval ops/Q5b_sonn_cutmix_eval.done \
  EVAL_SONN checkpoints_sonn_cutmix_200/best_model.pth 0.05 experiments/results/scanobjectnn_robustness_cutmix.json

# ---- Q6: RRS 标准增强对照 fp32 重跑（链尾大头 ~16h）----
step Q6_sonn_rrs ops/Q6_sonn_rrs.done \
  $PY train_fields_scaled.py $SONN_ARGS --sigma 0.05 --epochs 200 --batch_size 8 --seed 0 \
    --rrs-augment --no-amp --tag sonn_rrs_200
step Q6b_sonn_rrs_eval ops/Q6b_sonn_rrs_eval.done \
  EVAL_SONN checkpoints_sonn_rrs_200/best_model.pth 0.05 experiments/results/scanobjectnn_robustness_rrs.json

# ---- Q7: K 矩阵刷新 ----
step Q7_k3_refresh ops/Q7_k3_refresh.done \
  $PY experiments/report/k3_matrix.py

echo "[$(date '+%F %T')] [EQ] === 扩展队列全部完成 ===" >> "$LOG"
