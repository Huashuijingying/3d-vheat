"""DCTAug 臂 test 冻结诊断：① BN running stats NaN/inf/爆表检查 ② fp32 vs fp16 eval 对比。

在远程 /srv/3dvheat-ext 下用 vHeat env python 运行（训练继续占卡，本脚本 bs 小、可共存）。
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
print(f"ckpt: epoch={ck['epoch']} inst_miou={ck['instance_miou']*100:.2f}% "
      f"cls_miou={ck['class_miou']*100:.2f}%")

model = create_model(
    voxel_mode=a['voxel_mode'], sigma=a['sigma'], grid_size=a['grid_size'],
    backbone=a['backbone'], post_norm=a['post_norm'], num_parts=a['num_parts'],
    dct_augment=a['dct_augment'],
    dct_augment_skip=a.get('dct_augment_skip', ()),
)
model.load_state_dict(ck['model'])
model.cuda()

# ---- ① BN running stats 体检 ----
print('\n=== BN running stats check ===')
n_bn, n_bad = 0, 0
for n, m in model.named_modules():
    if isinstance(m, _BatchNorm):
        n_bn += 1
        rm, rv = m.running_mean, m.running_var
        nan = bool(torch.isnan(rm).any() or torch.isnan(rv).any())
        inf = bool(torch.isinf(rm).any() or torch.isinf(rv).any())
        big = float(rv.max()) > 1e4 or float(rm.abs().max()) > 1e4
        if nan or inf or big:
            n_bad += 1
            print(f"  BAD {n}: nan={nan} inf={inf} "
                  f"max|rm|={float(rm.abs().max()):.3e} max_rv={float(rv.max()):.3e}")
print(f"total BN={n_bn}, bad={n_bad}")

# ---- ② fp32 vs fp16 eval（前 24 batch 快速口径）----
print('\n=== fp32 vs fp16 quick eval (24 batches) ===')
pts = np.load('data/shapenetpart_test_points.npy')
lbl = np.load('data/shapenetpart_test_labels.npy')
dl = DataLoader(ShapeNetPartSeg(pts, lbl), batch_size=4, shuffle=False, num_workers=2)

def quick_eval(use_amp):
    model.eval()
    ious = []
    with torch.no_grad():
        for i, (p, l) in enumerate(dl):
            if i >= 24:
                break
            p, l = p.cuda(), l.cuda()
            if use_amp:
                with torch.autocast('cuda'):
                    pred = model(p).argmax(-1)
            else:
                pred = model(p).argmax(-1)
            for b in range(pred.shape[0]):
                cm = torch.bincount(l[b] * 50 + pred[b], minlength=2500)\
                    .reshape(50, 50).float()
                gt = cm.sum(1)
                pre = gt > 0
                u = cm.sum(0) + cm.sum(1) - cm.diag()
                ious.append((cm.diag()[pre] / u[pre].clamp(min=1)).mean().item())
    return float(np.mean(ious))

m32 = quick_eval(False)
m16 = quick_eval(True)
print(f"fp32 eval inst mIoU(24b): {m32*100:.2f}%")
print(f"fp16 eval inst mIoU(24b): {m16*100:.2f}%")
