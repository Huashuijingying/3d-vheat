#!/usr/bin/env bash
# ============================================================
# 3dvheat-ext · SNP 旋钮臂 + SONN 涨点链（v2 文件名版，幂等）
# 步骤: SNP σ0.2 → SNP DCTAug → SONN RRS → SONN σ0.15 → DCT弱化 → EMA
# ============================================================
set -u
cd /srv/3dvheat-ext
LOG=ops/logs/chain_r2v2.log
PY=/home/zxy/anaconda3/envs/vHeat/bin/python
mkdir -p ops/logs
export CUDA_VISIBLE_DEVICES=0

step () { local name=$1 done=$2; shift 2
  if [ -f "$done" ]; then echo "[$(date '+%F %T')] [R2v2] 跳过 $name (done)" >> "$LOG"; return 0; fi
  echo "[$(date '+%F %T')] [R2v2] 开始 $name" >> "$LOG"
  "$@" >> "ops/logs/${name}.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "[$(date '+%F %T')] [R2v2] FAIL $name rc=$rc" >> "$LOG"
    grep -m1 -B2 'CUDA out of memory' "ops/logs/${name}.out" >> "$LOG" 2>/dev/null
    exit $rc
  fi
  touch "$done"; echo "[$(date '+%F %T')] [R2v2] 完成 $name" >> "$LOG"
}

EVAL_SNP () { # $1=ckpt $2=sigma $3=out
  $PY experiments/eval_shapenetpart.py --ckpt "$1" \
    --test_points data/shapenetpart_test_points.npy --test_labels data/shapenetpart_test_labels.npy \
    --grid_size 32 --sigma "$2" --backbone small --num_classes 50 --batch_size 8 \
    --out "$3"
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
SNP_ARGS="--voxel_mode gaussian --grid_size 32 --backbone small --num_parts 50 --no-amp"

# ============ A. ShapeNetPart 旋钮臂（补 K 矩阵 pending 行） ============
step R2a_snp_s02 ops/R2a_snp_s02.done \
  $PY train_shapenetpart.py $SNP_ARGS --sigma 0.2 --epochs 200 --batch_size 8 --seed 0 \
    --tag snp_s02_200
step R2a_snp_s02_eval ops/R2a_snp_s02_eval.done \
  EVAL_SNP checkpoints_snp_s02_200/best_model.pth 0.2 experiments/results/shapenetpart_miou_s02.json
step R2a_snp_s02_rob ops/R2a_snp_s02_rob.done \
  $PY experiments/eval_shapenetc.py --ckpt checkpoints_snp_s02_200/best_model.pth \
    --grid_size 32 --sigma 0.2 --backbone small --num_classes 50 --batch_size 8 \
    --out experiments/results/shapenetc_s02.json

step R2a_snp_base_shc ops/R2a_snp_base_shc.done   EVAL_SNP checkpoints_shapenetpart_200/best_model.pth 0.05 experiments/results/shapenetc_base.json

step R2a_snp_dctaug ops/R2a_snp_dctaug.done \
  $PY train_shapenetpart.py $SNP_ARGS --sigma 0.05 --epochs 200 --batch_size 8 --seed 0 \
    --dct-augment --tag snp_dctaug_200
step R2a_snp_dctaug_eval ops/R2a_snp_dctaug_eval.done \
  EVAL_SNP checkpoints_snp_dctaug_200/best_model.pth 0.05 experiments/results/shapenetpart_miou_dctaug.json
step R2a_snp_dctaug_rob ops/R2a_snp_dctaug_rob.done \
  $PY experiments/eval_shapenetc.py --ckpt checkpoints_snp_dctaug_200/best_model.pth \
    --grid_size 32 --sigma 0.05 --backbone small --num_classes 50 --batch_size 8 \
    --out experiments/results/shapenetc_dctaug.json

# ============ B. SONN 标准增强消融对（RRS-only） ============
step R2b_sonn_rrs ops/R2b_sonn_rrs.done \
  $PY train_fields_scaled.py $SONN_ARGS --sigma 0.05 --epochs 200 --batch_size 8 --seed 0 \
    --rrs-augment --tag sonn_rrs_200
step R2b_sonn_rrs_eval ops/R2b_sonn_rrs_eval.done \
  EVAL_SONN checkpoints_sonn_rrs_200/best_model.pth 0.05 experiments/results/scanobjectnn_robustness_rrs.json

# ============ C/D/E. SONN 涨点：σ 剂量回扫 + DCTAug 弱化 + EMA ============
step R2c_sonn_s015 ops/R2c_sonn_s015.done \
  $PY train_fields_scaled.py $SONN_ARGS --sigma 0.15 --epochs 200 --batch_size 8 --seed 0 \
    --tag sonn_s015_200
step R2c_sonn_s015_eval ops/R2c_sonn_s015_eval.done \
  EVAL_SONN checkpoints_sonn_s015_200/best_model.pth 0.15 experiments/results/scanobjectnn_robustness_s015.json

step R2c_sonn_dctweak ops/R2c_sonn_dctweak.done \
  $PY train_fields_scaled.py $SONN_ARGS --sigma 0.15 --epochs 200 --batch_size 8 --seed 0 \
    --dct-augment --dct-augment-skip jitter \
    --tag sonn_dctweak_s015_200
step R2c_sonn_dctweak_eval ops/R2c_sonn_dctweak_eval.done \
  EVAL_SONN checkpoints_sonn_dctweak_s015_200/best_model.pth 0.15 experiments/results/scanobjectnn_robustness_dctweak.json

step R2c_sonn_ema ops/R2c_sonn_ema.done \
  $PY train_fields_scaled.py $SONN_ARGS --sigma 0.15 --epochs 200 --batch_size 8 --seed 0 \
    --dct-augment --dct-augment-skip jitter --ema --ema-decay 0.9995 \
    --tag sonn_dctweak_ema_200
step R2c_sonn_ema_eval ops/R2c_sonn_ema_eval.done \
  EVAL_SONN checkpoints_sonn_dctweak_ema_200/best_model.pth 0.15 experiments/results/scanobjectnn_robustness_dctweak_ema.json

touch ops/all_r2v2.done
echo "[$(date '+%F %T')] [R2v2] === R2v2 全链完成 ===" >> "$LOG"
