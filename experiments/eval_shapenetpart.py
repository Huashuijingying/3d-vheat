#!/usr/bin/env python3
"""ShapeNetPart 分割评估（线 B 评估侧）：加载约定 ckpt，在 test 集上输出
instance mIoU 与 class mIoU 双口径（另附全局逐部件口径与逐类明细）。

ckpt 契约（与 train_shapenetpart.py 双方约定，不得单方面更改）：
  ckpt = {"model": 含分割头的完整 state_dict,
          "config": {"grid_size": 32, "sigma": ..., "backbone": "small",
                     "points": 2048, "num_classes": 50}}
  文件名 runs_shapenetpart/best_model.pth。
  兼容说明：训练端当前另存 {"model", "args"}（无 "config" 键），加载器对
  两种格式均可读（args 键映射 grid_size/sigma/backbone/num_parts）。

指标口径（tests/experiments/test_eval_shapenetpart.py 有已知答案用例）：
  - instance mIoU：逐形状对「GT 中出现的部件类」算 IoU 再对形状取均值
    （与 train_shapenetpart.evaluate_seg 的逐形状口径一致，亦即
    PointNet/PointNet++ 的 instance mIoU 惯例）；
  - class mIoU：16 个形状大类各自类内形状 IoU 均值，再对类取均值
    （PointNet/PointNet++ 论文的 class mIoU 口径）；
  - part mIoU（全局）：逐部件类跨形状累计交/并后对出现的部件类取均值
    （第三口径，供与训练日志的 cls_miou 直接对照）。
  形状类别从 GT 部件标签按 SEG_CLASSES 表唯一反推（16 类部件区间不重不漏，
  已对 v0_normal 数据实测校验，见 tests）。

用法：
  env -u PYTHONPATH python experiments/eval_shapenetpart.py \
      --ckpt runs_shapenetpart/best_model.pth --out experiments/results/eval_shapenetpart.json
  # 管线自证（随机初始化权重）：
  env -u PYTHONPATH python experiments/eval_shapenetpart.py \
      --allow-random-weights --limit 100 --out experiments/results/eval_shapenetpart_random.json
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.common import BACKBONE_CONFIGS, seed_all, save_json, timestamp  # noqa: E402
from vheat3d.segmentation import VHeat3DSegmentation, VHeat3DSegmentationV2  # noqa: E402

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TEST_POINTS = os.path.join(BASE_DIR, "data", "shapenetpart_test_points.npy")
DEFAULT_TEST_LABELS = os.path.join(BASE_DIR, "data", "shapenetpart_test_labels.npy")
DEFAULT_RAW_ROOT = os.path.join(
    BASE_DIR, "data", "shapenetpart",
    "shapenetcore_partanno_segmentation_benchmark_v0_normal",
)

# 16 形状大类 → 部件标签区间（ShapeNetPart v0_normal 数据实测：
# 每类区间连续且不重不漏覆盖 0-49；tests 用原始数据断言校验）。
SEG_CLASSES = {
    "Airplane": [0, 1, 2, 3], "Bag": [4, 5], "Cap": [6, 7], "Car": [8, 9, 10, 11],
    "Chair": [12, 13, 14, 15], "Earphone": [16, 17, 18], "Guitar": [19, 20, 21],
    "Knife": [22, 23], "Lamp": [24, 25, 26, 27], "Laptop": [28, 29],
    "Motorbike": [30, 31, 32, 33, 34, 35], "Mug": [36, 37], "Pistol": [38, 39, 40],
    "Rocket": [41, 42, 43], "Skateboard": [44, 45, 46], "Table": [47, 48, 49],
}
_PART_TO_CAT = {p: c for c, parts in SEG_CLASSES.items() for p in parts}


def normalize_unit_sphere_batch(points: np.ndarray) -> np.ndarray:
    """逐形状去质心 + 最大半径缩放到单位球（幂等，与训练端 Dataset 一致）。"""
    pts = np.asarray(points, dtype=np.float32)
    centroid = pts.mean(axis=1, keepdims=True)
    pts = pts - centroid
    d = np.linalg.norm(pts, axis=2, keepdims=True).max(axis=1, keepdims=True)
    d = np.maximum(d, 1e-8)
    return (pts / d).astype(np.float32)


# ---------------------------------------------------------------------------
# 指标（纯函数，已知答案用例见 tests）
# ---------------------------------------------------------------------------
def shape_ious(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """逐形状 IoU：对该形状 GT 中出现的部件类算 IoU，形状内取均值。

    pred/gt: (N, P) int。返回 (N,) float64。
    """
    pred = np.asarray(pred)
    gt = np.asarray(gt)
    assert pred.shape == gt.shape, (pred.shape, gt.shape)
    n = gt.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        g, p = gt[i], pred[i]
        present = np.unique(g)
        ious = np.empty(len(present), dtype=np.float64)
        for j, part in enumerate(present):
            g_mask = g == part
            union = np.sum(g_mask | (p == part))
            inter = np.sum(g_mask & (p == part))
            ious[j] = inter / union if union > 0 else 1.0
        out[i] = ious.mean() if len(ious) else 1.0
    return out


def part_miou_global(pred: np.ndarray, gt: np.ndarray,
                     num_parts: int = 50) -> float:
    """全局逐部件口径：跨全部形状累计每部件类的交/并，再对「并集非零」的
    部件类取均值（与 train_shapenetpart.evaluate_seg 的 cls_miou 同口径）。"""
    pred = np.asarray(pred)
    gt = np.asarray(gt)
    inter = np.zeros(num_parts, dtype=np.int64)
    union = np.zeros(num_parts, dtype=np.int64)
    for part in range(num_parts):
        g_mask = gt == part
        p_mask = pred == part
        inter[part] = np.sum(g_mask & p_mask)
        union[part] = np.sum(g_mask | p_mask)
    valid = union > 0
    if not valid.any():
        return 1.0
    return float((inter[valid] / union[valid]).mean())


def categories_from_labels(gt: np.ndarray) -> List[str]:
    """从 GT 部件标签按 SEG_CLASSES 唯一反推每形状的大类名。

    正常数据每形状的部件必属同一大类；跨越两个大类的形状说明标签异常，
    直接报错（防口径静默失真）。
    """
    cats = []
    for i in range(gt.shape[0]):
        parts = set(np.unique(gt[i]).tolist())
        hit = {_PART_TO_CAT[p] for p in parts}
        if len(hit) != 1:
            raise ValueError("形状 %d 的 GT 部件 %r 跨大类 %r，标签异常"
                             % (i, sorted(parts), sorted(hit)))
        cats.append(hit.pop())
    return cats


def summarize_metrics(pred: np.ndarray, gt: np.ndarray,
                      categories: List[str]) -> Dict:
    """instance / class / part 三口径汇总。class mIoU = 类内形状 IoU 均值
    再对类取均值（类均衡口径）。"""
    per_shape = shape_ious(pred, gt)
    by_cat: Dict[str, List[float]] = {}
    for iou, cat in zip(per_shape, categories):
        by_cat.setdefault(cat, []).append(float(iou))
    per_category = {c: float(np.mean(v)) for c, v in by_cat.items()}
    return {
        "instance_miou": float(per_shape.mean()),
        "class_miou": float(np.mean(list(per_category.values()))),
        "part_miou_global": part_miou_global(pred, gt),
        "per_category": per_category,
        "n_shapes_per_category": {c: len(v) for c, v in by_cat.items()},
    }


def load_test_categories(raw_root: str = DEFAULT_RAW_ROOT) -> List[str]:
    """官方 shuffled_test_file_list.json + synsetoffset2category.txt
    给出逐形状大类名（顺序即 npy 行序，供独立交叉校验）。"""
    from data.shapenetpart import load_split_file_lists

    syn2cat = {}
    with open(os.path.join(raw_root, "synsetoffset2category.txt")) as f:
        for line in f.read().strip().splitlines():
            name, syn = line.split()
            syn2cat[syn] = name
    cats = []
    for path in load_split_file_lists(raw_root, "test"):
        syn = os.path.basename(os.path.dirname(path))
        cats.append(syn2cat[syn])
    return cats


# ---------------------------------------------------------------------------
# 模型构建 / ckpt 加载（契约）
# ---------------------------------------------------------------------------
def build_model_from_config(config: Dict, device: str = "cpu"
                            ) -> VHeat3DSegmentation:
    """按契约 config 构建 VHeat3DSegmentation（head_v2=True 时为 v2 细化头）。

    骨干构造与 train_shapenetpart.create_model 逐参数一致
    （= e7 协议：gaussian 体素 / σ / batch bounds / small 通道），
    保证 state_dict 键结构可严格对上。
    """
    backbone = str(config.get("backbone", "small"))
    grid_size = int(config.get("grid_size", 32))
    sigma = float(config.get("sigma", 0.05))
    num_classes = int(config.get("num_classes", config.get("num_parts", 50)))
    cfg = BACKBONE_CONFIGS[backbone]
    bounds_mode = str(config.get("bounds_mode", "batch"))
    head_cls = (VHeat3DSegmentationV2 if bool(config.get("head_v2", False))
                else VHeat3DSegmentation)
    model = head_cls(
        num_parts=num_classes,
        stage_channels=(cfg["dims"][1], cfg["dims"][2], cfg["dims"][3]),
        bounds_mode=bounds_mode,
        backbone_kwargs=dict(
            depths=cfg["depths"], dims=cfg["dims"],
            post_norm=bool(config.get("post_norm", False)), layer_scale=None,
            use_bottleneck=False,
            enable_dynamic_alpha=bool(config.get("enable_dynamic_alpha", True)),
            enable_high_freq_boost=False, drop_path_rate=0.2, mlp_ratio=4.0,
            dropout=0.1, grid_size=(grid_size, grid_size, grid_size),
            use_checkpoint=False, enable_dct_augment=False,
            voxel_mode=str(config.get("voxel_mode", "gaussian")),
            voxel_sigma=sigma,
            diffusion="heat", diffusion_steps=1, anisotropic=False,
            decay_sharpness=1.0, input_adaptive_k=False,
            voxel_bounds_mode=bounds_mode,
        ),
    )
    return model.to(device)


def load_model_from_ckpt(ckpt_path: str, device: str = "cpu"
                         ) -> Tuple[VHeat3DSegmentation, Dict]:
    """加载契约 ckpt（{"model","config"}；兼容训练端 {"model","args"}）。"""
    state = torch.load(ckpt_path, map_location=device)
    if not isinstance(state, dict) or "model" not in state:
        raise SystemExit("ckpt 缺少 'model' 键，不符合契约: %r" % ckpt_path)
    config = dict(state.get("config") or {})
    if not config:
        args = state.get("args") or {}
        if args:
            config = {"grid_size": args.get("grid_size", 32),
                      "sigma": args.get("sigma", 0.05),
                      "backbone": args.get("backbone", "small"),
                      "num_classes": args.get("num_parts", 50),
                      "head_v2": bool(args.get("head_v2", False))}
    config.setdefault("grid_size", 32)
    config.setdefault("sigma", 0.05)
    config.setdefault("backbone", "small")
    config.setdefault("num_classes", 50)
    config.setdefault("head_v2", False)
    model = build_model_from_config(config, device=device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model, config


# ---------------------------------------------------------------------------
# 评估循环
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model: torch.nn.Module, points: np.ndarray, labels: np.ndarray,
             batch_size: int = 8, device: str = "cuda",
             amp: bool = False) -> Dict:
    """整批前向 → 逐点 argmax → 三口径指标（batch 与训练一致，默认 8）。"""
    model.eval()
    points = normalize_unit_sphere_batch(points)
    labels = np.asarray(labels, dtype=np.int64)
    preds = np.empty(labels.shape, dtype=np.int64)
    correct = 0
    for i in range(0, len(points), batch_size):
        x = torch.from_numpy(points[i:i + batch_size]).float().to(device)
        with torch.autocast("cuda", enabled=amp and device.startswith("cuda")):
            logits = model(x)  # (B, N, num_parts)
        preds[i:i + batch_size] = logits.argmax(-1).cpu().numpy()
        correct += int((preds[i:i + batch_size] == labels[i:i + batch_size]).sum())
    point_acc = correct / labels.size
    categories = categories_from_labels(labels)
    out = summarize_metrics(preds, labels, categories)
    out["point_acc"] = float(point_acc)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ShapeNetPart 分割评估（双口径 mIoU）")
    p.add_argument("--ckpt", default=None, help="契约 ckpt 路径；缺省须配 --allow-random-weights")
    p.add_argument("--allow-random-weights", action="store_true",
                   help="随机初始化权重跑管线自证（不加载 ckpt）")
    p.add_argument("--test_points", default=DEFAULT_TEST_POINTS)
    p.add_argument("--test_labels", default=DEFAULT_TEST_LABELS)
    p.add_argument("--grid_size", type=int, default=32)
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--backbone", default="small")
    p.add_argument("--num_classes", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=8,
                   help="评估 batch，必须与训练 batch 一致（协议默认 8）")
    p.add_argument("--limit", type=int, default=0, help=">0 时只评前 N 个形状")
    p.add_argument("--seed", type=int, default=0, help="随机权重初始化种子")
    p.add_argument("--amp", action="store_true", help="启用 cuda autocast（默认 fp32）")
    p.add_argument("--head-v2", action="store_true",
                   help="按 v2 细化头（VHeat3DSegmentationV2）建模；加载 ckpt 时"
                        "优先读 ckpt 内 args.head_v2（自动识别），此开关用于"
                        "--allow-random-weights 管线自证或显式强制")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    return p


def run(argv: Optional[List[str]] = None) -> Dict:
    args = build_parser().parse_args(argv)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    config = {"grid_size": args.grid_size, "sigma": args.sigma,
              "backbone": args.backbone, "points": 2048,
              "num_classes": args.num_classes, "head_v2": bool(args.head_v2)}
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

    metrics = evaluate(model, points, labels, batch_size=args.batch_size,
                       device=device, amp=args.amp)
    report = {
        "dataset": "shapenetpart_test",
        "n_samples": int(len(points)),
        "batch_size": args.batch_size,
        "checkpoint": ckpt_name,
        "random_init": ckpt_name is None,
        "model_config": config,
        "instance_miou": metrics["instance_miou"],
        "class_miou": metrics["class_miou"],
        "part_miou_global": metrics["part_miou_global"],
        "point_acc": metrics["point_acc"],
        "per_category": metrics["per_category"],
        "n_shapes_per_category": metrics["n_shapes_per_category"],
        "meta": {"timestamp": timestamp(), "device": device, "amp": args.amp},
    }
    save_json(args.out, report)
    print("[OK] instance_mIoU=%.4f class_mIoU=%.4f part_mIoU=%.4f pt_acc=%.4f -> %s"
          % (report["instance_miou"], report["class_miou"],
             report["part_miou_global"], report["point_acc"], args.out))
    return report


if __name__ == "__main__":
    run()
