#!/usr/bin/env bash
# R 阶段链: ShapeNetPart 修复重训 + ScanObjectNN 三臂 (幂等, .done 跳过)
set -u
cd /srv/3dvheat-ext
LOG=ops/logs/chain_r.log
mkdir -p ops/logs
PY=/home/zxy/anaconda3/envs/vHeat/bin/python
export CUDA_VISIBLE_DEVICES=0

step () { # $1=name $2=done-file $3...=cmd
  local name=$1 done=$2; shift 2
  if [ -f "$done" ]; then echo "[$(date '+%F %T')] [R] 跳过 $name (done)" >> "$LOG"; return 0; fi
  echo "[$(date '+%F %T')] [R] 开始 $name" >> "$LOG"
  "$@" >> "ops/logs/${name}.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "[$(date '+%F %T')] [R] FAIL $name rc=$rc" >> "$LOG"
    grep -m1 -B2 'CUDA out of memory' "ops/logs/${name}.out" >> "$LOG" 2>/dev/null
    exit $rc
  fi
  touch "$done"
  echo "[$(date '+%F %T')] [R] 完成 $name" >> "$LOG"
}

# ---- R1: ShapeNetPart fp32 修复重训 200ep (~14h) ----
step R1_snp200 ops/R1_snp200.done \
  $PY train_shapenetpart.py --voxel_mode gaussian --sigma 0.05 --grid_size 32 \
    --backbone small --epochs 200 --batch_size 8 --seed 0 --no-amp \
    --tag shapenetpart_200

step R1_snp_eval ops/R1_snp_eval.done \
  $PY experiments/eval_shapenetpart.py --ckpt checkpoints_shapenetpart_200/best_model.pth \
    --grid_size 32 --sigma 0.05 --backbone small --num_classes 50 --batch_size 8 \
    --out experiments/results/shapenetpart_miou_200.json

step R1_snp_backup ops/R1_snp_backup.done \
  tar czf /srv/backup_3dvheat_ext/shapenetpart_200_$(date +%Y%m%d_%H%M).tar.gz \
    checkpoints_shapenetpart_200 logs_shapenetpart_200.txt experiments/results/shapenetpart_miou_200.json

# ---- R2: ScanObjectNN 三臂 (每臂 ~6.5h; 臂2/3 即旋钮验证) ----
# 臂1: 200ep 基线增强 (cosine 自然衰减, 其余同已完成的 100ep 基线)
step R2_sonn_200 ops/R2_sonn_200.done \
  $PY train_fields_scaled.py --voxel_mode gaussian --sigma 0.05 --grid_size 32 \
    --backbone small --epochs 200 --batch_size 8 --seed 0 --num_classes 15 \
    --train_points data/scanobjectnn_train_points.npy --train_labels data/scanobjectnn_train_labels.npy \
    --test_points data/scanobjectnn_test_points.npy --test_labels data/scanobjectnn_test_labels.npy \
    --tag sonn_pb_t50_rs_200

step R2_sonn200_eval ops/R2_sonn200_eval.done \
  bash -c "$PY experiments/eval_robustness.py --ckpt checkpoints_sonn_pb_t50_rs_200/best_model.pth \
    --data-pts data/scanobjectnn_test_points.npy --data-lbl data/scanobjectnn_test_labels.npy \
    --num-classes 15 --voxel-mode gaussian --sigma 0.05 --grid 32 --backbone small \
    --axes dropout coarse_quantize gaussian_noise fps rotation_yaw rotation_so3 --batch-size 8 --out experiments/results/scanobjectnn_robustness_200.json"

# 臂2: σ=0.2 (旋钮: 输入低通剂量) 200ep
step R2_sonn_s02 ops/R2_sonn_s02.done \
  $PY train_fields_scaled.py --voxel_mode gaussian --sigma 0.2 --grid_size 32 \
    --backbone small --epochs 200 --batch_size 8 --seed 0 --num_classes 15 \
    --train_points data/scanobjectnn_train_points.npy --train_labels data/scanobjectnn_train_labels.npy \
    --test_points data/scanobjectnn_test_points.npy --test_labels data/scanobjectnn_test_labels.npy \
    --tag sonn_pb_t50_rs_s02_200

step R2_sonns02_eval ops/R2_sonns02_eval.done \
  bash -c "$PY experiments/eval_robustness.py --ckpt checkpoints_sonn_pb_t50_rs_s02_200/best_model.pth \
    --data-pts data/scanobjectnn_test_points.npy --data-lbl data/scanobjectnn_test_labels.npy \
    --num-classes 15 --voxel-mode gaussian --sigma 0.2 --grid 32 --backbone small \
    --axes dropout coarse_quantize gaussian_noise fps rotation_yaw rotation_so3 --batch-size 8 --out experiments/results/scanobjectnn_robustness_s02.json"

# 臂3: 旗舰 = σ0.2 + DCTAug (旋钮: 训练期频域增强)
step R2_sonn_flagship ops/R2_sonn_flagship.done \
  $PY train_fields_scaled.py --voxel_mode gaussian --sigma 0.2 --grid_size 32 \
    --backbone small --epochs 200 --batch_size 8 --seed 0 --num_classes 15 --dct-augment \
    --train_points data/scanobjectnn_train_points.npy --train_labels data/scanobjectnn_train_labels.npy \
    --test_points data/scanobjectnn_test_points.npy --test_labels data/scanobjectnn_test_labels.npy \
    --tag sonn_pb_t50_rs_flagship_200

step R2_flagship_eval ops/R2_flagship_eval.done \
  bash -c "$PY experiments/eval_robustness.py --ckpt checkpoints_sonn_pb_t50_rs_flagship_200/best_model.pth \
    --data-pts data/scanobjectnn_test_points.npy --data-lbl data/scanobjectnn_test_labels.npy \
    --num-classes 15 --voxel-mode gaussian --sigma 0.2 --grid 32 --backbone small \
    --axes dropout coarse_quantize gaussian_noise fps rotation_yaw rotation_so3 --batch-size 8 --out experiments/results/scanobjectnn_robustness_flagship.json"

step R2_flagship_backup ops/R2_flagship_backup.done \
  tar czf /srv/backup_3dvheat_ext/sonn_arms_$(date +%Y%m%d_%H%M).tar.gz \
    checkpoints_sonn_pb_t50_rs_200 checkpoints_sonn_pb_t50_rs_s02_200 checkpoints_sonn_pb_t50_rs_flagship_200 \
    experiments/results/scanobjectnn_robustness_200.json experiments/results/scanobjectnn_robustness_s02.json \
    experiments/results/scanobjectnn_robustness_flagship.json

touch ops/all_r.done
echo "[$(date '+%F %T')] [R] === R 阶段全链完成 ===" >> "$LOG"
