#!/usr/bin/env python3
"""ShapeNetPart 分割频谱 TTA：原始 + DCT 低通两个 view 的逐点 logits 平均。

与 experiments/eval_tta_sonn.py 同思路（柱3 在分割任务上的对应格）：
把 VoxelFieldLowPass 前向 hook 挂到 model.backbone.voxelization 上，对每个
batch 做两次前向（原始场 / 低通场），fp32 下取逐点 logits 平均后 argmax。
输出 raw / lowpass / tta 三个口径的 inst mIoU、class mIoU、点精度。
指标函数全部复用 eval_shapenetpart（双口径契约一致）。

用法：
  env -u PYTHONPATH python experiments/eval_tta_shapenetpart.py \
      --ckpt checkpoints_shapenetpart_200/best_model.pth \
      --out experiments/results/shapenetpart_tta.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.common import seed_all, save_json, timestamp  # noqa: E402
from experiments.eval_robustness import field_lowpass_tensor  # noqa: E402
from experiments.eval_shapenetpart import (  # noqa: E402
    categories_from_labels, load_model_from_ckpt, normalize_unit_sphere_batch,
    shape_ious, summarize_metrics,
)


class VoxelFieldLowPass:
    """挂到 model.backbone.voxelization 的前向 hook：DCT → 低频保留 → IDCT。"""

    def __init__(self, model: torch.nn.Module, r: float):
        if not 0.0 < float(r) < 1.0:
            raise ValueError(f'lowpass cutoff 必须在 (0,1) 开区间内，收到 {r}')
        self.r = float(r)
        self.enabled = True
        self._handle = model.backbone.voxelization.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        if not self.enabled:
            return output
        f, mask = output
        return field_lowpass_tensor(f, self.r), mask

    def remove(self):
        self._handle.remove()


def eval_views(model, points, labels, batch_size, device, lowpass_r, limit=0):
    """返回 raw/lowpass/tta 三个口径的指标 dict。"""
    model.eval()
    points = normalize_unit_sphere_batch(points)
    labels = np.asarray(labels, dtype=np.int64)
    if limit:
        points, labels = points[:limit], labels[:limit]
    categories = categories_from_labels(labels)
    preds = {v: np.empty(labels.shape, dtype=np.int64)
             for v in ('raw', 'lowpass', 'tta')}
    hook = VoxelFieldLowPass(model, lowpass_r)
    try:
        with torch.no_grad():
            for i in range(0, len(points), batch_size):
                x = torch.from_numpy(points[i:i + batch_size]).float().to(device)
                hook.enabled = False
                logits_raw = model(x)
                hook.enabled = True
                logits_lp = model(x)
                logits_tta = (logits_raw.float() + logits_lp.float()) / 2.0
                preds['raw'][i:i + batch_size] = logits_raw.argmax(-1).cpu().numpy()
                preds['lowpass'][i:i + batch_size] = logits_lp.argmax(-1).cpu().numpy()
                preds['tta'][i:i + batch_size] = logits_tta.argmax(-1).cpu().numpy()
    finally:
        hook.remove()

    out = {}
    for v, p in preds.items():
        m = summarize_metrics(p, labels, categories)
        m['instance_miou_simple'] = float(np.mean(shape_ious(p, labels)))
        correct = int((p == labels).sum())
        m['point_acc'] = float(correct / labels.size)
        out[v] = m
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--lowpass-r', type=float, default=0.3)
    ap.add_argument('--limit', type=int, default=0, help='>0 时只评前 N 个（冒烟用）')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    seed_all(0)
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    points = np.load(os.path.join(base, 'data', 'shapenetpart_test_points.npy'))
    labels = np.load(os.path.join(base, 'data', 'shapenetpart_test_labels.npy'))

    model, config = load_model_from_ckpt(args.ckpt, device=args.device)
    result = eval_views(model, points, labels, args.batch_size, args.device,
                        args.lowpass_r, limit=args.limit)
    payload = {
        'checkpoint': args.ckpt, 'lowpass_r': args.lowpass_r,
        'n_samples': int(labels.shape[0]), 'meta': {
            'timestamp': timestamp(), 'device': args.device, 'amp': False,
        },
        **result,
    }
    save_json(args.out, payload)
    for v in ('raw', 'lowpass', 'tta'):
        m = result[v]
        print(f"{v:8s} inst={m['instance_miou_simple']*100:.2f} "
              f"point_acc={m['point_acc']*100:.2f}")


if __name__ == '__main__':
    main()
