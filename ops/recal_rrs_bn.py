"""RRS 臂 BN 重校准实验：验证"数据级增强同样污染 BN stats"假说。
加载 RRS ckpt → 用【未增强】训练数据重估 BN（precise BN, bs2×400）→ 存新 ckpt。
对照：原 RRS eval clean 64.4（未校准）。若显著回升 → BN 污染从"模块级增强"
升格为"任何强数据级增强"，且 RRS 在论文里拿到更公平的数字。
"""
import os, sys
import numpy as np
import torch
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, '/srv/3dvheat-ext')
os.chdir('/srv/3dvheat-ext')

from experiments.common import build_model, load_checkpoint, seed_all

seed_all(0)
DEVICE = 'cuda'
CKPT = 'checkpoints_sonn_rrs_200/best_model.pth'
OUT = 'checkpoints_sonn_rrs_200/best_model_recalbn.pth'

model = build_model(voxel_mode='gaussian', sigma=0.05, grid_size=32,
                    backbone='small', dct_augment=False, device=DEVICE,
                    diffusion='heat', diffusion_steps=1, anisotropic=False,
                    decay_sharpness=1.0, enable_dynamic_alpha=True,
                    input_adaptive_k=False, num_classes=15)
load_checkpoint(model, CKPT, device=DEVICE)

# 干净（未增强）训练数据，逐样本单位球归一化（与仓库数据集类一致）
pts = np.load('data/scanobjectnn_train_points.npy', mmap_mode='r')[:8000]
arr = np.array(pts, dtype=np.float32)
c = arr.mean(axis=1, keepdims=True)
arr = arr - c
d = np.linalg.norm(arr, axis=2, keepdims=True).max(axis=1, keepdims=True)
arr = arr / np.maximum(d, 1e-8)
loader = DataLoader(TensorDataset(torch.from_numpy(arr)), batch_size=2,
                    shuffle=True, num_workers=0)

# precise BN：reset + momentum=None 累积平均（与 train_fields_scaled 同款，fp32）
model.eval()
bns = [m for m in model.modules() if isinstance(m, _BatchNorm)]
saved = [m.momentum for m in bns]
for m in bns:
    m.reset_running_stats()
    m.momentum = None
    m.train()
n = 400
with torch.no_grad():
    for i, (batch,) in enumerate(loader):
        if i >= n:
            break
        model(batch.to(DEVICE))
for m, mom in zip(bns, saved):
    m.momentum = mom
model.eval()

os.makedirs(os.path.dirname(OUT), exist_ok=True)
torch.save(model.state_dict(), OUT)
print(f'recalibrated BN over {n} clean batches (bs2) -> {OUT}')
