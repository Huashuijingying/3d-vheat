"""vHeat3D 分割头（ShapeNetPart 线 B，见 docs/spec-ext-pipelines.md）。

输入 = 骨干多尺度体素特征（stage2 16³/C128 + stage3 8³/C256 + stage4 4³/C512，
取自 VHeat3DMigrated.forward_multiscale）+ 逐点坐标。
结构：逐层 ConvTranspose3d 反卷积上采样 + 跳连拼接 → 1×1×1 conv →
逐体素 logits (B, num_parts, G, G, G) → 按 sparse_voxelization 相同的
坐标约定 trilinear 采样回逐点 logits (B, N, num_parts)。
新增参数 <5M（small 通道下约 3.8M）。

v2（逐点特征细化，追加不替换）：SegmentationHeadV2 在 v1 体素分支之上，
对每个点再拼接（归一化 xyz + v1 逐点 logits + stage2 特征 trilinear 采样值）
→ 2 层 MLP（hidden 128, GELU）→ 残差修正 delta，logits_v2 = logits_v1 + delta。
细化分支新增参数约 3 万（<3M）；fp32 训练（自定义 Conv3d CUDA 算子 backward
与 fp16 不兼容）。
"""

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def points_to_grid_coords(points: torch.Tensor, bounds_mode: str = "batch") -> torch.Tensor:
    """点云坐标 → grid_sample 网格坐标（与 SparseVoxelization 严格互逆）。

    体素化的索引方式是 idx = floor(norm * (G-1))，norm 为点按
    （batch 或逐样本）min/max 归一化到 [0,1] 的坐标（除数 +1e-6，clamp 0..1），
    体素中心 i 位于 norm = i/(G-1)。grid_sample 的 align_corners=True 恰好把
    -1/+1 映射到首/末体素中心，故 grid = 2*norm - 1。

    Args:
        points: (B, N, 3) 原始点坐标
        bounds_mode: 'batch'（逐轴全局 min/max，与体素化默认一致）或
            'per_sample'（逐样本 min/max）
    Returns:
        (B, N, 3)，分量顺序 (x, y, z)，值域 [-1, 1]
    """
    assert bounds_mode in ("batch", "per_sample"), bounds_mode
    if bounds_mode == "batch":
        mn = points.reshape(-1, 3).min(dim=0).values
        mx = points.reshape(-1, 3).max(dim=0).values
        norm = (points - mn) / (mx - mn + 1e-6)
    else:
        mn = points.min(dim=1, keepdim=True).values
        mx = points.max(dim=1, keepdim=True).values
        norm = (points - mn) / (mx - mn + 1e-6)
    norm = norm.clamp(0.0, 1.0)
    return norm * 2.0 - 1.0


def sample_voxel_logits(
    voxel: torch.Tensor, grid: torch.Tensor, mode: str = "bilinear"
) -> torch.Tensor:
    """逐体素 logits 按 trilinear 采样回逐点 logits。

    Args:
        voxel: (B, C, D, H, W)（D↔z, H↔y, W↔x，与体素化一致）
        grid: (B, N, 3)，(x, y, z) 顺序、[-1,1] 的 grid_sample 坐标
        mode: 'bilinear'（默认，对应协议中的 trilinear）或 'nearest'
    Returns:
        (B, N, C)
    """
    if grid.dtype != voxel.dtype:
        grid = grid.to(voxel.dtype)
    b, c = voxel.shape[0], voxel.shape[1]
    g = grid.reshape(b, 1, 1, -1, 3)
    out = F.grid_sample(
        voxel, g, mode=mode, padding_mode="border", align_corners=True
    )  # (B, C, 1, 1, N)
    return out.reshape(b, c, -1).transpose(1, 2)


class SegmentationHead(nn.Module):
    """多尺度体素特征 → 逐点部件 logits 的分割头。

    Args:
        stage_channels: (stage2, stage3, stage4) 的通道数，
            small 骨干为 (128, 256, 512)
        num_parts: 部件类别数（ShapeNetPart = 50）
        widths: 三个解码层级的通道（默认 (256, 128, 64)，
            small 通道下总参数约 3.8M < 5M）
    """

    def __init__(
        self,
        stage_channels: Sequence[int] = (128, 256, 512),
        num_parts: int = 50,
        widths: Sequence[int] = (256, 128, 64),
    ):
        super().__init__()
        c2, c3, c4 = (int(c) for c in stage_channels)
        w3, w2, w1 = (int(w) for w in widths)

        # stage4 (4³) → stage3 分辨率 (8³)
        self.up3 = nn.ConvTranspose3d(c4, w3, kernel_size=2, stride=2)
        self.fuse3 = nn.Sequential(
            nn.Conv3d(w3 + c3, w3, kernel_size=1, bias=False),
            nn.BatchNorm3d(w3),
            nn.GELU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv3d(w3, w3, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(w3),
            nn.GELU(),
        )
        # stage3 分辨率 (8³) → stage2 分辨率 (16³)
        self.up2 = nn.ConvTranspose3d(w3, w2, kernel_size=2, stride=2)
        self.fuse2 = nn.Sequential(
            nn.Conv3d(w2 + c2, w2, kernel_size=1, bias=False),
            nn.BatchNorm3d(w2),
            nn.GELU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv3d(w2, w2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(w2),
            nn.GELU(),
        )
        # stage2 分辨率 (16³) → 全分辨率 (32³)
        self.up1 = nn.ConvTranspose3d(w2, w1, kernel_size=2, stride=2)
        # 1×1×1 conv → 逐体素 logits
        self.classifier = nn.Sequential(
            nn.Conv3d(w1, w1, kernel_size=1, bias=False),
            nn.BatchNorm3d(w1),
            nn.GELU(),
            nn.Conv3d(w1, num_parts, kernel_size=1),
        )
        self.num_parts = num_parts

    def forward(
        self,
        feats: List[torch.Tensor],
        points: torch.Tensor,
        bounds_mode: str = "batch",
    ) -> torch.Tensor:
        """前向。

        Args:
            feats: [stage2, stage3, stage4] 多尺度特征
                （forward_multiscale 的后三个输出）
            points: (B, N, 3) 原始点坐标（用于采样回逐点）
        Returns:
            (B, N, num_parts) 逐点 logits
        """
        f2, f3, f4 = feats[-3], feats[-2], feats[-1]

        x = self.up3(f4)                       # (B, w3, 8, 8, 8)
        x = self.conv3(self.fuse3(torch.cat([x, f3], dim=1)))
        x = self.up2(x)                        # (B, w2, 16, 16, 16)
        x = self.conv2(self.fuse2(torch.cat([x, f2], dim=1)))
        x = self.up1(x)                        # (B, w1, G, G, G)

        voxel_logits = self.classifier(x)      # (B, num_parts, G, G, G)
        grid = points_to_grid_coords(points, bounds_mode=bounds_mode)
        return sample_voxel_logits(voxel_logits, grid)


class SegmentationHeadV2(SegmentationHead):
    """v2 分割头 = v1 体素分支（原样继承，不替换）+ 逐点特征细化残差。

    细化分支：每点拼接
        [归一化 xyz (3) | v1 逐点 logits (num_parts) | stage2 特征 trilinear
         采样值 (C_stage2)]
    → Linear(→hidden) → GELU → Linear(→num_parts) 得残差 delta，
    输出 logits_v2 = logits_v1 + delta（logits_v1 是逐点采样值，边界处天然
    受体素分辨率限制；细化分支直接看逐点坐标与 logits，学边界修正）。
    新增参数（small 通道 / num_parts=50）：
        (3+50+128)*128+128 + 128*50+50 = 29,746 ≈ 3 万 < 3M。
    """

    def __init__(
        self,
        stage_channels: Sequence[int] = (128, 256, 512),
        num_parts: int = 50,
        widths: Sequence[int] = (256, 128, 64),
        refine_hidden: int = 128,
    ):
        super().__init__(stage_channels=stage_channels, num_parts=num_parts,
                         widths=widths)
        c2 = int(stage_channels[0])
        in_dim = 3 + num_parts + c2
        self.refine_hidden = int(refine_hidden)
        self.refine = nn.Sequential(
            nn.Linear(in_dim, self.refine_hidden),
            nn.GELU(),
            nn.Linear(self.refine_hidden, num_parts),
        )

    def refine_input(
        self,
        points: torch.Tensor,
        voxel_point_logits: torch.Tensor,
        f2: torch.Tensor,
        bounds_mode: str = "batch",
    ) -> torch.Tensor:
        """拼接逐点细化输入 (B, N, 3 + num_parts + C_stage2)。

        归一化 xyz 取与体素化一致、值域 [0,1] 的 min/max 归一化坐标
        （即 grid_sample 坐标 (grid+1)/2 还原回来的 norm）。
        """
        grid = points_to_grid_coords(points, bounds_mode=bounds_mode)  # (B, N, 3)
        norm_xyz = (grid + 1.0) / 2.0
        f2_pts = sample_voxel_logits(f2, grid)  # (B, N, C_stage2)
        # autocast 评估路径下 voxel_point_logits/f2_pts 可能是 fp16，统一 dtype
        norm_xyz = norm_xyz.to(voxel_point_logits.dtype)
        f2_pts = f2_pts.to(voxel_point_logits.dtype)
        return torch.cat([norm_xyz, voxel_point_logits, f2_pts], dim=-1)

    def forward(
        self,
        feats: List[torch.Tensor],
        points: torch.Tensor,
        bounds_mode: str = "batch",
    ) -> torch.Tensor:
        """前向：(B, N, num_parts) 逐点 logits = v1 体素分支 + 细化残差。"""
        voxel_point_logits = super().forward(feats, points, bounds_mode=bounds_mode)
        delta = self.refine(
            self.refine_input(points, voxel_point_logits, feats[-3],
                              bounds_mode=bounds_mode)
        )
        return voxel_point_logits + delta


class VHeat3DSegmentation(nn.Module):
    """骨干（VHeat3DMigrated）+ 分割头 的完整分割模型。

    forward_multiscale 给出 [stage1, stage2, stage3, stage4]，
    头取后三个（stage2/3/4）。骨干的分类头保留但分割路径不使用
    （与 train_fields_scaled.py 的骨干构造保持一致）。
    """

    def __init__(
        self,
        num_parts: int = 50,
        stage_channels: Sequence[int] = (128, 256, 512),
        bounds_mode: str = "batch",
        backbone_kwargs: Optional[dict] = None,
    ):
        super().__init__()
        from ..modules.vheat3d_migrated import VHeat3DMigrated

        self.backbone = VHeat3DMigrated(num_classes=num_parts, **(backbone_kwargs or {}))
        self.head = SegmentationHead(stage_channels=stage_channels, num_parts=num_parts)
        self.bounds_mode = bounds_mode

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        feats = self.backbone.forward_multiscale(points)
        return self.head(feats, points, bounds_mode=self.bounds_mode)


class VHeat3DSegmentationV2(VHeat3DSegmentation):
    """骨干（VHeat3DMigrated）+ v2 分割头（体素 U-Net + 逐点细化残差）。

    骨干与 VHeat3DSegmentation 完全一致（同名参数），仅把头换成
    SegmentationHeadV2；相对 v1 的参数增量 = 细化分支（<3M）。
    """

    def __init__(
        self,
        num_parts: int = 50,
        stage_channels: Sequence[int] = (128, 256, 512),
        bounds_mode: str = "batch",
        backbone_kwargs: Optional[dict] = None,
        refine_hidden: int = 128,
    ):
        super().__init__(
            num_parts=num_parts, stage_channels=stage_channels,
            bounds_mode=bounds_mode, backbone_kwargs=backbone_kwargs,
        )
        self.head = SegmentationHeadV2(
            stage_channels=stage_channels, num_parts=num_parts,
            refine_hidden=refine_hidden,
        )
