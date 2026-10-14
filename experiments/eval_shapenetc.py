#!/usr/bin/env python3
"""ShapeNet-C 分割鲁棒性评估（线 B 评估侧）：读取 experiments/gen_shapenetc.py
生成的损坏测试数据，逐损坏 × severity 评估分割 mIoU，输出三组结果：

  1) miou_raw                   逐损坏 × severity 的 mIoU 原值全表（论文主口径）
  2) rmce                       相对 clean 的相对鲁棒性（官方 RmCE 形状、clean 自归一）
  3) mce_approx_vs_pointnetpp   mCE 近似归一聚合（辅助口径，见下方定义与来源）

mCE 归一口径说明（重要，勿当官方 mCE 引用）：
  Ren et al. 的官方 ShapeNet-C mCE 以 DGCNN 为参考、severity 聚合，且官方未发表
  PointNet++（或 DGCNN）的 per-severity mIoU 绝对值（可查来源仅有 Table 8 的
  比值与全损坏平均 mIoU）。经确认采用如下近似：
      CE_i = mean_l(1 - miou_{i,l}) / <参考误差>,  mCE = mean_i CE_i
      <参考误差> = 1 - 0.857 = 0.143
  0.857 为 Ren et al., "Benchmarking Robustness of 3D Point Cloud Recognition
  against Common Corruptions"（PointCloud-C preprint）Table 8 中 PointNet++ 的
  全损坏平均 mIoU，即把参考误差均摊到各 severity；且官方第 7 损坏为 add_local
  之外的口径差异见 gen_shapenetc.py。因此本值仅作 PointNet++ 归一的辅助聚合，
  论文引用以 miou_raw + rmce 原值为主。

用法：
  env -u PYTHONPATH python experiments/eval_shapenetc.py \
      --ckpt runs_shapenetpart/best_model.pth \
      --out experiments/results/eval_shapenetc.json
  # 若损坏数据尚未生成，请先运行：experiments/gen_shapenetc.py
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.common import seed_all, save_json, timestamp  # noqa: E402
from experiments.eval_shapenetpart import (  # noqa: E402
    BASE_DIR, build_model_from_config, evaluate, load_model_from_ckpt,
)

DEFAULT_SHAPENETC_DIR = os.path.join(BASE_DIR, "data", "shapenetc")
DEFAULT_TEST_POINTS = os.path.join(BASE_DIR, "data", "shapenetpart_test_points.npy")
DEFAULT_TEST_LABELS = os.path.join(BASE_DIR, "data", "shapenetpart_test_labels.npy")

# Ren et al., PointCloud-C preprint Table 8：PointNet++ 全损坏平均 mIoU = 0.857
POINTNETPP_REF_ERROR = 1.0 - 0.857
MCE_DEFINITION = {
    "name": "mce_approx_vs_pointnetpp",
    "formula": "CE_i = mean_l(1 - miou_i,l) / ref_error; mCE = mean_i CE_i",
    "ref_error": POINTNETPP_REF_ERROR,
    "source": "Ren et al., 'Benchmarking Robustness of 3D Point Cloud Recognition "
              "against Common Corruptions'（PointCloud-C preprint）Table 8："
              "PointNet++ 全损坏平均 mIoU=0.857，参考误差均摊到各 severity；"
              "近似归一口径，非官方 mCE（官方为 DGCNN 归一、severity 聚合，"
              "且未发表 per-severity 绝对值）",
}


def mce_approx(miou_raw: Dict[str, Dict[int, float]],
               ref_error: float = POINTNETPP_REF_ERROR) -> float:
    """近似 mCE：每损坏 severity 平均误差除以参考误差，再对损坏取均值。"""
    ces = []
    for cor in sorted(miou_raw):
        errs = [1.0 - v for v in miou_raw[cor].values()]
        ces.append((sum(errs) / len(errs)) / ref_error)
    return sum(ces) / len(ces)


def rmce(clean_miou: float, corrupt_miou: float) -> float:
    """官方 RmCE 形状（本文 clean 自归一）：相对 clean 的相对性能下降。"""
    return (clean_miou - corrupt_miou) / clean_miou


def load_shapenetc_index(shapenetc_dir: str) -> Dict:
    index_path = os.path.join(shapenetc_dir, "index.json")
    if not os.path.exists(index_path):
        raise SystemExit("缺少 %s：请先运行 experiments/gen_shapenetc.py 生成损坏数据"
                         % index_path)
    with open(index_path) as f:
        index = json.load(f)
    missing = [cor for cor in index["corruptions"]
               if not os.path.exists(os.path.join(shapenetc_dir, index["files"][cor]))]
    if missing:
        raise SystemExit("缺少损坏数据 %r：请先运行 experiments/gen_shapenetc.py 生成"
                         % missing)
    return index


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ShapeNet-C 逐损坏 × severity 评估 + mCE/RmCE")
    p.add_argument("--ckpt", default=None, help="契约 ckpt 路径；缺省须配 --allow-random-weights")
    p.add_argument("--allow-random-weights", action="store_true")
    p.add_argument("--shapenetc_dir", default=DEFAULT_SHAPENETC_DIR)
    p.add_argument("--test_points", default=DEFAULT_TEST_POINTS)
    p.add_argument("--test_labels", default=DEFAULT_TEST_LABELS)
    p.add_argument("--grid_size", type=int, default=32)
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--backbone", default="small")
    p.add_argument("--num_classes", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=8,
                   help="评估 batch，必须与训练 batch 一致（协议默认 8）")
    p.add_argument("--limit", type=int, default=0, help=">0 时只评前 N 个形状（clean 与损坏同子集）")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    return p


def run(argv: Optional[List[str]] = None) -> Dict:
    args = build_parser().parse_args(argv)

    # 先校验损坏数据在位（缺数据时给出生成提示，避免白跑模型）
    index = load_shapenetc_index(args.shapenetc_dir)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    config = {"grid_size": args.grid_size, "sigma": args.sigma,
              "backbone": args.backbone, "points": 2048,
              "num_classes": args.num_classes}
    ckpt_name = None
    if args.ckpt:
        model, config = load_model_from_ckpt(args.ckpt, device=device)
        ckpt_name = args.ckpt
    else:
        if not args.allow_random_weights:
            raise SystemExit("--ckpt required unless --allow-random-weights is set")
        seed_all(args.seed)
        model = build_model_from_config(config, device=device)
        model.eval()

    points = np.load(args.test_points)
    labels = np.load(args.test_labels)
    assert len(points) == len(labels), (len(points), len(labels))
    if args.limit:
        points, labels = points[:args.limit], labels[:args.limit]

    clean = evaluate(model, points, labels, batch_size=args.batch_size,
                     device=device, amp=args.amp)

    miou_raw: Dict[str, Dict[str, float]] = {}
    extra_raw: Dict[str, Dict[str, Dict[str, float]]] = {}
    for cor in index["corruptions"]:
        npz = np.load(os.path.join(args.shapenetc_dir, index["files"][cor]))
        miou_raw[cor] = {}
        extra_raw[cor] = {}
        for sev_key in index["npz_keys"]:  # s1..s5
            corrupted = npz[sev_key]
            if args.limit:
                corrupted = corrupted[:args.limit]
            m = evaluate(model, corrupted, labels, batch_size=args.batch_size,
                         device=device, amp=args.amp)
            miou_raw[cor][sev_key] = m["instance_miou"]
            extra_raw[cor][sev_key] = {
                "class_miou": m["class_miou"],
                "part_miou_global": m["part_miou_global"],
                "point_acc": m["point_acc"],
            }
        print("  %s: instance mIoU %s" % (
            cor, ["%.4f" % miou_raw[cor][k] for k in index["npz_keys"]]), flush=True)

    clean_miou = clean["instance_miou"]
    rmce_per_cor = {cor: rmce(clean_miou, float(np.mean(list(m.values()))))
                    for cor, m in miou_raw.items()}
    report = {
        "dataset": "shapenetc",
        "n_samples": int(len(points)),
        "batch_size": args.batch_size,
        "checkpoint": ckpt_name,
        "random_init": ckpt_name is None,
        "model_config": config,
        "corruptions": index["corruptions"],
        "severities": index["severities"],
        "clean": {k: clean[k] for k in
                  ("instance_miou", "class_miou", "part_miou_global", "point_acc")},
        # 论文主口径：逐损坏 × severity mIoU 原值全表
        "miou_raw": miou_raw,
        "miou_raw_extra": extra_raw,
        # 相对鲁棒性（官方 RmCE 形状、clean 自归一）
        "rmce": rmce_per_cor,
        "rmce_mean": float(np.mean(list(rmce_per_cor.values()))),
        # 辅助聚合：PointNet++ 参考误差归一的近似 mCE（见 MCE_DEFINITION）
        "mce_approx_vs_pointnetpp": mce_approx(miou_raw),
        "mce_definition": MCE_DEFINITION,
        "meta": {"timestamp": timestamp(), "device": device, "amp": args.amp,
                 "shapenetc_dir": args.shapenetc_dir,
                 "corruption_definitions": index.get("definition_sources", {})},
    }
    save_json(args.out, report)
    print("[OK] clean instance mIoU=%.4f  rmce_mean=%.4f  "
          "mce_approx_vs_pointnetpp=%.4f -> %s"
          % (clean_miou, report["rmce_mean"],
             report["mce_approx_vs_pointnetpp"], args.out))
    return report


if __name__ == "__main__":
    run()
