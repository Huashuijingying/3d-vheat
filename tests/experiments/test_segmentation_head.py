"""分割头与分割模型测试（TDD，先于实现编写）。

约定来源：
  - docs/spec-ext-pipelines.md 线 B：分割头 = stage2 16³/C128 + stage3 8³/C256
    + stage4 4³/C512 多尺度特征，反卷积上采样拼接 → 1×1×1 conv → 逐体素 logits
    → trilinear 采样回逐点；参数量 <5M。
  - 坐标约定与 vheat3d/modules/sparse_voxelization.py 严格互逆：
      点先按 batch（或逐样本）min/max 归一化到 [0,1]（除数 +1e-6，clamp 0..1），
      体素索引 = floor(norm * (G-1))，即体素中心 i 对应归一化坐标 i/(G-1)；
      因此 grid_sample 必须用 align_corners=True 且 grid = 2*norm - 1。

覆盖：
  - SegmentationHead 前向形状 (B, N, num_parts)，参数量 <5M（small 通道）
  - 体素→点 trilinear 采样：体素中心处取值精确；中点取两邻值平均
  - points_to_grid_coords 的 batch / per_sample 两种归一化
  - 梯度回传到头参数与多尺度特征
  - backbone.forward_multiscale：4 个 stage 输出形状，末级与 forward_features 一致
  - VHeat3DSegmentation 端到端前向
"""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.shapenetpart import PART_NUM
from vheat3d.modules.vheat3d_migrated import VHeat3DMigrated
from vheat3d.segmentation.head import (
    SegmentationHead,
    VHeat3DSegmentation,
    points_to_grid_coords,
    sample_voxel_logits,
)

SMALL_STAGE_CHANNELS = (128, 256, 512)  # stage2/3/4，对齐 small 骨干（dims 64/128/256/512）
TINY_STAGE_CHANNELS = (64, 128, 256)  # stage2/3/4，对齐 tiny 骨干（dims 32/64/128/256）


def _small_feats(batch=2):
    """small 骨干 stage2/3/4 的多尺度特征形状。"""
    torch.manual_seed(0)
    return [
        torch.randn(batch, 128, 16, 16, 16),  # stage2
        torch.randn(batch, 256, 8, 8, 8),  # stage3
        torch.randn(batch, 512, 4, 4, 4),  # stage4
    ]


def _tiny_backbone(grid_size=16):
    return VHeat3DMigrated(
        num_classes=PART_NUM,
        depths=[1, 1, 1, 1],
        dims=[32, 64, 128, 256],
        grid_size=(grid_size, grid_size, grid_size),
        voxel_mode="gaussian",
        voxel_sigma=0.05,
        dropout=0.0,
        use_bottleneck=False,
        enable_high_freq_boost=False,
        layer_scale=None,
    )


# ---------------------------------------------------------------- SegmentationHead


def test_head_output_shape_small_channels():
    head = SegmentationHead(stage_channels=SMALL_STAGE_CHANNELS, num_parts=PART_NUM)
    head.eval()
    feats = _small_feats(batch=2)
    points = torch.randn(2, 100, 3)
    with torch.no_grad():
        out = head(feats, points)
    assert out.shape == (2, 100, PART_NUM)
    assert torch.isfinite(out).all()


def test_head_num_parts_configurable():
    head = SegmentationHead(stage_channels=SMALL_STAGE_CHANNELS, num_parts=13)
    head.eval()
    with torch.no_grad():
        out = head(_small_feats(batch=1), torch.randn(1, 50, 3))
    assert out.shape == (1, 50, 13)


def test_head_param_budget_under_5m_small():
    head = SegmentationHead(stage_channels=SMALL_STAGE_CHANNELS, num_parts=PART_NUM)
    n_params = sum(p.numel() for p in head.parameters())
    assert n_params < 5_000_000, f"分割头参数量 {n_params:,} 超出 5M 预算"


def test_head_backward_flows_to_params_and_features():
    head = SegmentationHead(stage_channels=TINY_STAGE_CHANNELS, num_parts=PART_NUM)
    torch.manual_seed(1)
    feats = [
        torch.randn(2, 64, 8, 8, 8, requires_grad=True),
        torch.randn(2, 128, 4, 4, 4, requires_grad=True),
        torch.randn(2, 256, 2, 2, 2, requires_grad=True),
    ]
    points = torch.randn(2, 32, 3)
    out = head(feats, points)
    out.sum().backward()
    for i, f in enumerate(feats):
        assert f.grad is not None and torch.isfinite(f.grad).all()
        assert f.grad.abs().sum() > 0, f"stage{i} 特征无梯度"
    for name, p in head.named_parameters():
        assert p.grad is not None, f"头参数 {name} 无梯度"
        assert torch.isfinite(p.grad).all()


# ------------------------------------------------- 体素坐标约定与 trilinear 采样


def test_points_to_grid_coords_batch_mode():
    # batch 模式：按整个 batch 的逐轴全局 min/max 归一化（与
    # sparse_voxelization._voxelize 的 bounds 计算一致）
    s0 = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.5, 0.25]])
    s1 = torch.tensor([[2.0, 3.0, 3.0], [4.0, 4.0, 4.0]])
    points = torch.stack([s0, s1])  # (2, 2, 3)
    grid = points_to_grid_coords(points, bounds_mode="batch")
    mn = points.reshape(-1, 3).min(dim=0).values
    mx = points.reshape(-1, 3).max(dim=0).values
    expected = ((points - mn) / (mx - mn + 1e-6)).clamp(0.0, 1.0) * 2.0 - 1.0
    assert torch.allclose(grid, expected, atol=1e-6)
    # 全局 min 点映射到 -1，全局 max 点映射到 +1
    assert torch.allclose(grid[0, 0], torch.full((3,), -1.0), atol=1e-4)
    assert torch.allclose(grid[1, 1], torch.full((3,), 1.0), atol=1e-4)


def test_points_to_grid_coords_per_sample_mode():
    s0 = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    s1 = torch.tensor([[2.0, 2.0, 2.0], [4.0, 4.0, 4.0]])
    points = torch.stack([s0, s1])
    grid = points_to_grid_coords(points, bounds_mode="per_sample")
    # 每个样本各自 min -> -1，max -> +1
    assert torch.allclose(grid[0, 0], torch.full((3,), -1.0), atol=1e-4)
    assert torch.allclose(grid[0, 1], torch.full((3,), 1.0), atol=1e-4)
    assert torch.allclose(grid[1, 0], torch.full((3,), -1.0), atol=1e-4)
    assert torch.allclose(grid[1, 1], torch.full((3,), 1.0), atol=1e-4)


def test_sample_voxel_logits_exact_at_voxel_centers():
    # G=4：体素中心 i 的归一化坐标为 i/(G-1)；点置于全部体素中心，
    # 经 points_to_grid_coords（bounds 恰为 [0,1]）后采样值必须与该体素值
    # 精确一致（align_corners=True 约定；grid x/y/z ↔ 体素 W/H/D）。
    g = 4
    torch.manual_seed(3)
    voxel = torch.randn(1, 3, g, g, g)
    zz, yy, xx = torch.meshgrid(
        torch.arange(g, dtype=torch.float32),
        torch.arange(g, dtype=torch.float32),
        torch.arange(g, dtype=torch.float32),
        indexing="ij",
    )
    centers = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3) / (g - 1)  # (x,y,z)
    points = centers.unsqueeze(0)  # (1, 64, 3)，含 (0,0,0) 与 (1,1,1) 角点
    grid = points_to_grid_coords(points, bounds_mode="batch")
    out = sample_voxel_logits(voxel, grid)  # (1, 64, 3)
    # voxel 以 (D=z, H=y, W=x) 展平，与 centers 的 (x,y,z) 枚举逐行对应
    expected = voxel.reshape(3, -1).t().unsqueeze(0)  # (1, 64, 3)
    assert torch.allclose(out, expected, atol=1e-5)


def test_sample_voxel_logits_midpoint_is_neighbor_average():
    # G=4，x 方向中点 0.5 位于中心 1/3 与 2/3 正中间：采样值 = 两邻体素平均。
    # 用 (0,0,0)/(1,1,1) 角点固定 bounds 为 [0,1]³。
    g = 4
    voxel = torch.arange(g**3, dtype=torch.float32).reshape(1, 1, g, g, g)
    points = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.5, 0.0, 0.0]]])
    grid = points_to_grid_coords(points, bounds_mode="batch")
    out = sample_voxel_logits(voxel, grid)
    v1 = voxel[0, 0, 0, 0, 1]  # (z=0, y=0, W=1)
    v2 = voxel[0, 0, 0, 0, 2]  # (z=0, y=0, W=2)
    assert torch.allclose(out[0, 2, 0], (v1 + v2) / 2.0, atol=1e-5)


def test_sample_voxel_logits_shape_and_grad():
    torch.manual_seed(4)
    voxel = torch.randn(2, 5, 4, 4, 4, requires_grad=True)
    points = torch.rand(2, 10, 3)
    out = sample_voxel_logits(voxel, points)
    assert out.shape == (2, 10, 5)
    out.sum().backward()
    assert voxel.grad is not None and torch.isfinite(voxel.grad).all()


# ------------------------------------------------- backbone 多尺度前向与整模型


def test_forward_multiscale_stage_shapes():
    model = _tiny_backbone(grid_size=16)
    model.eval()
    points = torch.rand(2, 64, 3)
    with torch.no_grad():
        feats = model.forward_multiscale(points)
    assert len(feats) == 4
    shapes = [tuple(f.shape) for f in feats]
    assert shapes == [
        (2, 32, 16, 16, 16),  # stage1
        (2, 64, 8, 8, 8),  # stage2
        (2, 128, 4, 4, 4),  # stage3
        (2, 256, 2, 2, 2),  # stage4
    ]


def test_forward_multiscale_last_matches_forward_features():
    model = _tiny_backbone(grid_size=16)
    model.eval()
    torch.manual_seed(5)
    points = torch.rand(2, 64, 3)
    with torch.no_grad():
        feats = model.forward_multiscale(points)
        single = model.forward_features(points)
    assert torch.allclose(feats[-1], single, atol=1e-5), (
        "forward_multiscale 末级输出必须与 forward_features 完全一致"
    )


def test_full_segmentation_model_forward():
    torch.manual_seed(6)
    model = VHeat3DSegmentation(
        num_parts=PART_NUM,
        stage_channels=TINY_STAGE_CHANNELS,
        backbone_kwargs=dict(
            depths=[1, 1, 1, 1],
            dims=[32, 64, 128, 256],
            grid_size=(16, 16, 16),
            voxel_mode="gaussian",
            voxel_sigma=0.05,
            dropout=0.0,
            use_bottleneck=False,
            enable_high_freq_boost=False,
            layer_scale=None,
        ),
    )
    model.eval()
    points = torch.rand(2, 64, 3)
    with torch.no_grad():
        out = model(points)
    assert out.shape == (2, 64, PART_NUM)
    assert torch.isfinite(out).all()


def test_full_segmentation_model_backward():
    torch.manual_seed(7)
    model = VHeat3DSegmentation(
        num_parts=PART_NUM,
        stage_channels=TINY_STAGE_CHANNELS,
        backbone_kwargs=dict(
            depths=[1, 1, 1, 1],
            dims=[32, 64, 128, 256],
            grid_size=(16, 16, 16),
            voxel_mode="gaussian",
            voxel_sigma=0.05,
            dropout=0.0,
            use_bottleneck=False,
            enable_high_freq_boost=False,
            layer_scale=None,
        ),
    )
    model.train()
    points = torch.rand(2, 64, 3)
    labels = torch.randint(0, PART_NUM, (2, 64))
    out = model(points)
    loss = torch.nn.functional.cross_entropy(
        out.reshape(-1, PART_NUM), labels.reshape(-1)
    )
    loss.backward()
    head_grads = [
        n for n, p in model.head.named_parameters() if p.grad is not None
    ]
    assert head_grads, "分割头无梯度"
    backbone_grads = [
        n for n, p in model.backbone.named_parameters() if p.grad is not None
    ]
    assert backbone_grads, "骨干无梯度"
