"""VoxNet 系第二骨干（跨骨干验证专用，2026-10-14）。

σ 低通与 DCTAug 两个旋钮定义在体素场的 DCT 频域上（vheat3d_migrated
forward_features 的 voxelization → dct_augment 段），因此跨骨干不换输入
表示：本类逐字复用 SparseVoxelization（含 σ 高斯距离场）与 DCTAugment，
后接无热扩散的普通 3D ResNet。跨骨干对比因此是严格单变量（骨干架构），
体素化参数 / 增强算子 / bounds 语义 / 训练协议全部与 vHeat 臂一致。
点云骨干（DGCNN 类）消费 xyz 坐标，σ/DCTAug 无法作用于坐标通道，搬过去
等于重新定义旋钮，不在本轮范围。

接口与 VHeat3DMigrated 对齐:
  - forward((B,N,3)) -> logits (B, num_classes)
  - .dct_augment 可被 train_fields_scaled._get_dct_aug_module 定位
  - 含 BatchNorm3d，可被 calibrate_bn_stats 重估（DCTAug 臂防 BN 污染）
"""
import torch
import torch.nn as nn

from vheat3d.modules.sparse_voxelization import SparseVoxelization
from vheat3d.operators.dct_augment import DCTAugment, probs_from_skip


class BasicBlock3D(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(cout)
        self.conv2 = nn.Conv3d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(cout)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(
                nn.Conv3d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm3d(cout),
            )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + identity)


class VoxelCNN(nn.Module):
    """同体素输入管线的普通 3D CNN：32³ → 16³ → 8³ → 4³，全局平均池化出 logits。"""

    def __init__(self, num_classes: int = 40, grid_size: int = 32,
                 voxel_mode: str = 'gaussian', voxel_sigma: float = 0.05,
                 voxel_bounds_mode: str = 'batch',
                 enable_dct_augment: bool = False, dct_augment_skip=(),
                 widths=(32, 64, 128, 256), dropout: float = 0.1):
        super().__init__()
        g = (grid_size, grid_size, grid_size)
        self.grid_size = g
        self.num_classes = num_classes
        self.voxelization = SparseVoxelization(
            voxel_size=0.1, grid_size=g, voxel_mode=voxel_mode,
            sigma=voxel_sigma, bounds_mode=voxel_bounds_mode,
        )
        self.dct_augment = (
            DCTAugment(None, probs=probs_from_skip(tuple(dct_augment_skip)))
            if enable_dct_augment else nn.Identity())
        w0, w1, w2, w3 = widths
        self.feature_proj = nn.Sequential(
            nn.Conv3d(1, w0, 3, padding=1, bias=False),
            nn.BatchNorm3d(w0),
            nn.ReLU(inplace=True),
        )
        self.stages = nn.ModuleList([
            nn.Sequential(BasicBlock3D(w0, w1, stride=2), BasicBlock3D(w1, w1)),
            nn.Sequential(BasicBlock3D(w1, w2, stride=2), BasicBlock3D(w2, w2)),
            nn.Sequential(BasicBlock3D(w2, w3, stride=2), BasicBlock3D(w3, w3)),
        ])
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(w3, num_classes),
        )

    def forward_features_field(self, x: torch.Tensor) -> torch.Tensor:
        voxel_features, mask = self.voxelization(x)
        if isinstance(self.dct_augment, DCTAugment):
            voxel_features = self.dct_augment(voxel_features, mask)
        out = self.feature_proj(voxel_features)
        for stage in self.stages:
            out = stage(out)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features_field(x))
