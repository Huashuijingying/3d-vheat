"""ScanObjectNN 测试时频谱 TTA：原始 + DCT 低通两个 view，logits 平均（fp32 推理）。

实现思路参考 experiments/eval_robustness.py 的 --field-lowpass：在
model.voxelization 输出的体素场上做 DCT → 频域掩码（保留频率半径 < r 的低频）
→ IDCT。本脚本对每个 batch 做两次前向（原始场 / 低通场），fp32 下取 logits
平均后再 argmax，输出 raw / lowpass / tta 三个口径的 clean 精度。

不用 autocast：自定义 Conv3d CUDA 算子 backward 与 fp16 不兼容，推理一律 fp32。
"""
import argparse
import os
import sys
from contextlib import contextmanager
from typing import Dict, Optional

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.common import (  # noqa: E402
    build_model, load_checkpoint, load_points_and_labels, save_json, seed_all, timestamp,
)
from experiments.eval_robustness import field_lowpass_tensor  # noqa: E402


class VoxelFieldLowPass:
    """挂在 model.voxelization 上的前向 hook：对体素场做 DCT 低通（r<1 保留低频）。"""

    def __init__(self, model: torch.nn.Module, r: float):
        if not 0.0 < float(r) < 1.0:
            raise ValueError(f"lowpass cutoff 必须在 (0,1) 开区间内，收到 {r}")
        self.r = float(r)
        self._handle = model.voxelization.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        f, mask = output
        return field_lowpass_tensor(f, self.r), mask

    def remove(self) -> None:
        self._handle.remove()


@contextmanager
def voxel_lowpass(model: torch.nn.Module, r: float):
    """临时给 model 挂低通 hook，退出 with 块时自动摘除。"""
    lp = VoxelFieldLowPass(model, r)
    try:
        yield lp
    finally:
        lp.remove()


@torch.no_grad()
def forward_tta_logits(model: torch.nn.Module, x: torch.Tensor,
                       lowpass_r: Optional[float] = None) -> torch.Tensor:
    """两个 view 的 fp32 logits 平均；lowpass_r 为 None 或 >=1 时退化为单 view。"""
    logits_raw = model(x).float()
    if lowpass_r is None or lowpass_r >= 1.0:
        return logits_raw
    with voxel_lowpass(model, lowpass_r):
        logits_lp = model(x).float()
    return (logits_raw + logits_lp) / 2.0


@torch.no_grad()
def evaluate_tta(model: torch.nn.Module, pts: np.ndarray, lbls: np.ndarray,
                 batch_size: int = 8, device: str = "cuda",
                 lowpass_r: float = 0.5) -> Dict:
    """一次遍历同时统计 raw / lowpass / tta 三个口径的 clean 精度（fp32 推理）。"""
    model.eval()
    n = len(pts)
    c_raw = c_lp = c_tta = 0
    for i in range(0, n, batch_size):
        x = torch.from_numpy(pts[i:i + batch_size]).float().to(device)
        y = torch.from_numpy(lbls[i:i + batch_size]).long().to(device)
        logits_raw = model(x).float()
        with voxel_lowpass(model, lowpass_r):
            logits_lp = model(x).float()
        c_raw += (logits_raw.argmax(1) == y).sum().item()
        c_lp += (logits_lp.argmax(1) == y).sum().item()
        c_tta += (((logits_raw + logits_lp) / 2.0).argmax(1) == y).sum().item()
    return {
        "raw": {"acc": c_raw / n, "n": n},
        "lowpass": {"acc": c_lp / n, "n": n, "cutoff": float(lowpass_r)},
        "tta": {"acc": c_tta / n, "n": n},
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument("--allow-random-weights", action="store_true")
    p.add_argument("--data-pts", type=str, default="data/scanobjectnn_test_points.npy")
    p.add_argument("--data-lbl", type=str, default="data/scanobjectnn_test_labels.npy")
    p.add_argument("--num-classes", type=int, default=15,
                   help="分类头类别数（ScanObjectNN 用 15）")
    p.add_argument("--voxel-mode", type=str, default="gaussian")
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--grid", type=int, default=32)
    p.add_argument("--backbone", type=str, default="small")
    p.add_argument("--lowpass", type=float, default=0.5,
                   help="DCT 低通截断频率半径 r ∈ (0,1)，只保留低频做第二 view")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="0 = 全测试集")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out", type=str, required=True)
    return p


def run(argv=None) -> Dict:
    args = build_parser().parse_args(argv)
    seed_all(args.seed)

    pts, lbls = load_points_and_labels(args.data_pts, args.data_lbl)
    if args.limit:
        pts, lbls = pts[:args.limit], lbls[:args.limit]

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    model = build_model(voxel_mode=args.voxel_mode, sigma=args.sigma,
                        grid_size=args.grid, backbone=args.backbone,
                        device=device, num_classes=args.num_classes)
    if args.ckpt:
        load_checkpoint(model, args.ckpt, device=device)
    elif not args.allow_random_weights:
        raise SystemExit("--ckpt required unless --allow-random-weights is set")
    model.eval()

    result = evaluate_tta(model, pts, lbls, batch_size=args.batch_size,
                          device=device, lowpass_r=args.lowpass)

    payload = {
        "meta": {
            "ckpt": args.ckpt, "voxel_mode": args.voxel_mode, "sigma": args.sigma,
            "grid": args.grid, "backbone": args.backbone,
            "num_classes": args.num_classes, "lowpass": args.lowpass,
            "batch_size": args.batch_size, "device": device,
            "fp32": True, "seed": args.seed,
            "n_samples": int(len(pts)), "timestamp": timestamp(),
        },
        **result,
    }
    save_json(args.out, payload)
    print(f"[OK] wrote {args.out} | raw={result['raw']['acc']:.4f} "
          f"lowpass={result['lowpass']['acc']:.4f} tta={result['tta']['acc']:.4f} "
          f"n={result['tta']['n']}")
    return payload


if __name__ == "__main__":
    run()
