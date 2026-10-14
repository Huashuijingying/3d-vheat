#!/usr/bin/env bash
# S 阶段链: ShapeNetPart head-v2 300ep fp32 重训 + mIoU 评估 + 备份
# (幂等, .done 跳过; 先写好不启动)
#
# 触发条件: 等待 R 阶段全链完成标记 ops/all_r.done 出现（每 300s 轮询一次），
#           出现后 GPU 已空闲，才开始 S 阶段训练。
# 启动方式(等 R 链自然结束后自动接力):
#   setsid nohup bash ops/chain_s_phase.sh >> ops/logs/chain_s_console.log 2>&1 &
set -u
cd /srv/3dvheat-ext
LOG=ops/logs/chain_s.log
mkdir -p ops/logs /srv/backup_3dvheat_ext
PY=/home/zxy/anaconda3/envs/vHeat/bin/python
export CUDA_VISIBLE_DEVICES=0

step () { # $1=name $2=done-file $3...=cmd
  local name=$1 done=$2; shift 2
  if [ -f "$done" ]; then echo "[$(date '+%F %T')] [S] 跳过 $name (done)" >> "$LOG"; return 0; fi
  echo "[$(date '+%F %T')] [S] 开始 $name" >> "$LOG"
  "$@" >> "ops/logs/${name}.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "[$(date '+%F %T')] [S] FAIL $name rc=$rc" >> "$LOG"
    grep -m1 -B2 'CUDA out of memory' "ops/logs/${name}.out" >> "$LOG" 2>/dev/null
    exit $rc
  fi
  touch "$done"
  echo "[$(date '+%F %T')] [S] 完成 $name" >> "$LOG"
}

# ---- S0: 轮询等待 R 阶段全链完成（all_r.done 由 ops/run_r_phase.sh 末尾 touch）----
while [ ! -f ops/all_r.done ]; do
  echo "[$(date '+%F %T')] [S] 等待 ops/all_r.done ..." >> "$LOG"
  sleep 300
done
echo "[$(date '+%F %T')] [S] 检测到 ops/all_r.done，R 链已全部完成" >> "$LOG"

# ---- S1: ShapeNetPart head-v2 300ep fp32（v1 体素分支 + 逐点细化残差）----
# fp32（--no-amp）：自定义 Conv3d CUDA 算子 backward 与 fp16 不兼容；
# 训练脚本内建 clip_grad_norm_(1.0) 与非有限 loss 防护。
step S1_snp_v2_300 ops/S1_snp_v2_300.done \
  $PY train_shapenetpart.py --voxel_mode gaussian --sigma 0.05 --grid_size 32 \
    --backbone small --head-v2 --epochs 300 --lr 5e-4 --batch_size 8 --seed 0 --no-amp \
    --tag shapenetpart_v2

# ---- S2: mIoU 评估（双口径，ckpt 内 args.head_v2 自动识别 v2 头）----
step S2_snp_v2_eval ops/S2_snp_v2_eval.done \
  $PY experiments/eval_shapenetpart.py --ckpt checkpoints_shapenetpart_v2/best_model.pth \
    --grid_size 32 --sigma 0.05 --backbone small --num_classes 50 --batch_size 8 \
    --out experiments/results/shapenetpart_miou_v2.json

# ---- S3: 备份 ckpt/日志/结果 ----
step S3_snp_v2_backup ops/S3_snp_v2_backup.done \
  tar czf /srv/backup_3dvheat_ext/shapenetpart_v2_$(date +%Y%m%d_%H%M).tar.gz \
    checkpoints_shapenetpart_v2 logs_shapenetpart_v2.txt experiments/results/shapenetpart_miou_v2.json

touch ops/all_s.done
echo "[$(date '+%F %T')] [S] === S 阶段全链完成 ===" >> "$LOG"
