"""PointCutMix-R（随机替换变体）点云增强，供 train_fields_scaled.py --cutmix 使用。

参考 PointCutMix: Regularization Strategy for Point Cloud Classification
(Kim et al., NeurIPS 2021, github.com/cgeorig/PointCutMix) 的随机替换变体：
对 batch 内配对样本（i, perm(i)），把样本 A 的随机 n_r 个点替换为样本 B 的
对应索引点，标签按替换比例混合：loss = λ·CE(out, y_A) + (1-λ)·CE(out, y_B)。
λ ~ Beta(alpha, alpha)，截断到 [0.2, 0.8]。
（官方最优传输/匹配版本待 github 可达后对拍替换；本变体为其论文内
PointCutMix-R 简化档，作为"前沿强增强"对照组使用，论文中如实注明。）
"""
import numpy as np
import torch


def pointcutmix_random(pts, lbls, alpha=1.0, min_lam=0.2, max_lam=0.8):
    """pts: (B, N, 3) on device; lbls: (B,) long。返回 (mixed, lam, y_a, y_b)。"""
    lam = float(np.random.beta(alpha, alpha))
    lam = min(max(lam, min_lam), max_lam)
    B, N, _ = pts.shape
    perm = torch.randperm(B, device=pts.device)
    n_r = max(1, int(round(lam * N)))
    idx = torch.randperm(N, device=pts.device)[:n_r]
    mixed = pts.clone()
    mixed[:, idx, :] = pts[perm][:, idx, :]
    return mixed, lam, lbls, lbls[perm]
