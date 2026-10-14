"""决定性实验：权重本身在无增强输入下是否还能工作？

实验 B：precise BN —— reset 全部 BN stats，fp32、无增强前向刷 100 个训练 batch
        （累积平均），再用同口径 fp32 eval 测试集。
实验 C：AdaBN 极限 —— 全模型 eval（dropout/DCTAugment 关）但 BN 保持 train 模式，
        直接过测试集（归一化与统计都用测试 batch stats）。
若 B 恢复（>=20%）→ 根因=BN stats 记录了增强分布，修复=fp32 版校准。
若 B 仍烂而 C 恢复 → stats 之外 running stats 与权重双重适配，看 C 的上限。
若 C 也烂 → 权重离开增强分布完全失效，模块级增强路线本身不可行。
"""
import os, sys
sys.path.insert(0, '/srv/3dvheat-ext')
os.chdir('/srv/3dvheat-ext')

import numpy as np
import torch
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.data import DataLoader

from train_shapenetpart import create_model, ShapeNetPartSeg

CKPT = 'checkpoints_snp_dctaug_200/best_model.pth'
ck = torch.load(CKPT, map_location='cpu')
a = ck['args']
model = create_model(
    voxel_mode=a['voxel_mode'], sigma=a['sigma'], grid_size=a['grid_size'],
    backbone=a['backbone'], post_norm=a['post_norm'], num_parts=a['num_parts'],
    dct_augment=a['dct_augment'], dct_augment_skip=a.get('dct_augment_skip', ()),
)
model.load_state_dict(ck['model'])
model.cuda()

train_pts = np.load('data/shapenetpart_train_points.npy')
train_lbl = np.load('data/shapenetpart_train_labels.npy')
test_pts = np.load('data/shapenetpart_test_points.npy')
test_lbl = np.load('data/shapenetpart_test_labels.npy')
train_dl = DataLoader(ShapeNetPartSeg(train_pts, train_lbl), batch_size=8,
                      shuffle=True, num_workers=2)
test_dl = DataLoader(ShapeNetPartSeg(test_pts, test_lbl), batch_size=4,
                     shuffle=False, num_workers=2)


def quick_eval(loader, max_batches=24, keep_bn_train=False):
    model.eval()
    if keep_bn_train:
        for mm in model.modules():
            if isinstance(mm, _BatchNorm):
                mm.train()
    ious = []
    with torch.no_grad():
        for i, (p, l) in enumerate(loader):
            if i >= max_batches:
                break
            p, l = p.cuda(), l.cuda()
            pred = model(p).argmax(-1)
            for b in range(pred.shape[0]):
                cm = torch.bincount(l[b] * 50 + pred[b], minlength=2500)\
                    .reshape(50, 50).float()
                pre = cm.sum(1) > 0
                u = cm.sum(0) + cm.sum(1) - cm.diag()
                ious.append((cm.diag()[pre] / u[pre].clamp(min=1)).mean().item())
    return float(np.mean(ious))


def set_bn_train_only(m):
    model.eval()
    for mm in m.modules():
        if isinstance(mm, _BatchNorm):
            mm.train()


bns = [m for m in model.modules() if isinstance(m, _BatchNorm)]

# ---- 实验 B：precise BN（fp32 无增强刷训练数据）----
print('=== Exp B: precise BN (fp32, no-aug train batches) ===')
for m in bns:
    m.reset_running_stats()
    m.momentum = None  # 累积平均
set_bn_train_only(model)
with torch.no_grad():
    for i, (p, _) in enumerate(train_dl):
        if i >= 100:
            break
        model(p.cuda())
model.eval()
print(f"B: fp32 eval inst mIoU(24b) = {quick_eval(test_dl)*100:.2f}%")

# ---- 实验 C：AdaBN 极限（测试集 batch stats 直接前向）----
print('=== Exp C: AdaBN upper bound (test batch stats) ===')
with torch.no_grad():
    acc = quick_eval(test_dl, keep_bn_train=True)
model.eval()
print(f"C: batch-stats eval inst mIoU(24b) = {acc*100:.2f}%")
