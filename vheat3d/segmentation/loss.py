"""ShapeNetPart 分割损失（线 B）：逐点交叉熵 + 部件类别频率权重。

部件类别高度不平衡（如 chair 的 seat 远多于 other），用逆频率权重
w_c ∝ total / (num_parts * max(count_c, 1)) 归一化到均值 1 后作为
F.cross_entropy 的 class weight；零频类取未归一化均值权重（避免除零，
也不参与实际损失因为无样本）。训练时用全训练集统计一次权重以保证
权重稳定，不随 batch 组成波动。
"""

from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def class_frequencies(labels, num_parts: int = 50) -> torch.Tensor:
    """统计部件类别频率。

    Args:
        labels: (..., ) 或 (B, N) 的部件标签（int）
        num_parts: 部件类别数
    Returns:
        (num_parts,) 的计数张量（long）
    """
    labels = torch.as_tensor(labels)
    return torch.bincount(labels.reshape(-1).long(), minlength=num_parts)


def inverse_frequency_weights(counts, eps: float = 1.0) -> torch.Tensor:
    """逆频率类别权重，归一化到均值 1。

    w_c = total / (num_parts * max(count_c, 1))，再做 w /= w.mean()；
    零频类的 max(count_c, 1) 兜底使其等于未归一化均值权重。
    """
    counts = torch.as_tensor(counts, dtype=torch.float32)
    total = counts.sum()
    w = total / (counts.numel() * counts.clamp(min=eps))
    return w / w.mean()


class SegmentationLoss(nn.Module):
    """逐点交叉熵 + 类别频率权重。

    Args:
        num_parts: 部件类别数（ShapeNetPart = 50）
        class_weights: 预计算的 (num_parts,) 权重（推荐用全训练集统计，
            见 train_shapenetpart.py）；None 时按当前 batch 的类别频率现算
        label_smoothing: 交叉熵标签平滑
    """

    def __init__(
        self,
        num_parts: int = 50,
        class_weights: Optional[Union[torch.Tensor, str]] = None,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.num_parts = num_parts
        self.label_smoothing = label_smoothing
        if class_weights is None or isinstance(class_weights, str):
            self.register_buffer("class_weights", torch.empty(0), persistent=False)
            self._use_batch_weights = True
        else:
            self.register_buffer(
                "class_weights",
                torch.as_tensor(class_weights, dtype=torch.float32).clone(),
                persistent=False,
            )
            assert self.class_weights.shape == (num_parts,), (
                f"class_weights 形状 {tuple(self.class_weights.shape)} != ({num_parts},)"
            )
            self._use_batch_weights = False

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """计算加权逐点交叉熵。

        Args:
            logits: (B, N, num_parts) 逐点 logits
            labels: (B, N) 部件标签
        Returns:
            标量损失
        """
        assert logits.ndim == 3 and logits.shape[2] == self.num_parts, (
            f"logits 形状 {tuple(logits.shape)} 与 num_parts={self.num_parts} 不符"
        )
        if self._use_batch_weights:
            weight = inverse_frequency_weights(
                class_frequencies(labels, self.num_parts)
            ).to(logits.device)
        else:
            weight = self.class_weights
        return F.cross_entropy(
            logits.reshape(-1, self.num_parts),
            labels.reshape(-1).long(),
            weight=weight.to(device=logits.device, dtype=logits.dtype),
            label_smoothing=self.label_smoothing,
        )


def boundary_flags(points: torch.Tensor, lbl: torch.Tensor,
                   k: int = 8, thresh: float = 0.25) -> torch.Tensor:
    """逐点边界标记：空间 k 近邻中异标签占比 > thresh 记为边界点。

    Args:
        points: (B, N, 3) 点坐标
        lbl: (B, N) 部件标签
    Returns:
        (B, N) float32 标记（1=边界）
    """
    B, N = lbl.shape
    d = torch.cdist(points, points)                      # (B, N, N)
    eye = torch.eye(N, device=d.device, dtype=d.dtype)
    d = d + eye.unsqueeze(0) * 1e10                      # 排除自身
    knn = d.topk(k, dim=-1, largest=False).indices       # (B, N, k) 不含自身
    neigh_lbl = lbl.gather(1, knn.reshape(B, -1)).reshape(B, N, k)
    diff = (neigh_lbl != lbl.unsqueeze(-1)).float().mean(-1)
    return (diff > thresh).float()


def pointwise_weighted_ce(logits: torch.Tensor, lbl: torch.Tensor,
                          class_w: torch.Tensor, pt_w: torch.Tensor) -> torch.Tensor:
    """逐点权重交叉熵：ce_i * w_i 的加权和（w 归一到和为 1）。

    Args:
        logits: (B, N, C)，lbl: (B, N)，class_w: (C,)，pt_w: (B, N)
    """
    ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), lbl.reshape(-1).long(),
        weight=class_w.to(device=logits.device, dtype=logits.dtype) if isinstance(class_w, torch.Tensor) else class_w,
        reduction="none")
    w = pt_w.reshape(-1).to(device=ce.device, dtype=ce.dtype)
    return (ce * w).sum() / w.sum()
