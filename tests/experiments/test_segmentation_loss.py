"""分割损失测试（TDD，先于实现编写）。

覆盖：
  - 类别频率统计与逆频率权重（零频类取均值权重，权重均值归一为 1）
  - 逐点交叉熵数值：与 F.cross_entropy 手工对齐（均衡/非均衡/预置权重）
  - 完美预测损失趋近 0；label_smoothing 生效
  - 反向传播：logits 梯度有限且非零
  - head + loss 集成：端到端反传
"""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.shapenetpart import PART_NUM
from vheat3d.segmentation.loss import (
    SegmentationLoss,
    class_frequencies,
    inverse_frequency_weights,
)

NUM_PARTS = 4  # 测试用小类别数


# ---------------------------------------------------------------- 频率与权重


def test_class_frequencies_counts_all_points():
    labels = torch.tensor([[0, 0, 1], [3, 1, 1]])
    counts = class_frequencies(labels, num_parts=NUM_PARTS)
    assert counts.shape == (NUM_PARTS,)
    assert counts.tolist() == [2, 3, 0, 1]
    assert counts.sum() == labels.numel()


def test_inverse_frequency_weights_formula():
    # counts (3,1)：w0 = 4/(4*3) = 1/3, w1 = 4/(4*1) = 1，均值 (1/3+1)/2 = 2/3，
    # 归一化后 (0.5, 1.5)。
    counts = torch.tensor([3, 1])
    w = inverse_frequency_weights(counts)
    assert torch.allclose(w, torch.tensor([0.5, 1.5]), atol=1e-6)


def test_inverse_frequency_weights_mean_one_and_zero_count_safe():
    torch.manual_seed(0)
    labels = torch.multinomial(torch.arange(1.0, NUM_PARTS + 1), 500, replacement=True)
    counts = class_frequencies(labels, num_parts=NUM_PARTS)
    counts[2] = 0  # 人为制造零频类
    w = inverse_frequency_weights(counts)
    assert w.shape == (NUM_PARTS,)
    assert abs(w.mean().item() - 1.0) < 1e-5
    assert torch.isfinite(w).all() and (w > 0).all()
    # 零频类的权重等于未归一化均值（即总数/(类别数)），归一化后仍为有限正数


# ---------------------------------------------------------------- 损失数值


def _random_logits(batch=2, n=10, c=NUM_PARTS, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, n, c, generator=g)


def test_balanced_labels_match_unweighted_ce():
    # 每类点数相同 -> 逆频率权重全部相等（均值 1）-> 等价于不加权 CE
    labels = torch.arange(NUM_PARTS).repeat(3).reshape(2, 6)
    logits = _random_logits(batch=2, n=6)
    loss = SegmentationLoss(num_parts=NUM_PARTS)(logits, labels)
    ref = F.cross_entropy(
        logits.reshape(-1, NUM_PARTS), labels.reshape(-1)
    )
    assert torch.allclose(loss, ref, atol=1e-6)


def test_weighted_ce_matches_manual():
    labels = torch.tensor([[0, 0, 0, 1]])
    logits = _random_logits(batch=1, n=4, c=2, seed=3)
    loss = SegmentationLoss(num_parts=2)(logits, labels)
    w = inverse_frequency_weights(torch.tensor([3, 1]))
    ref = F.cross_entropy(logits.reshape(-1, 2), labels.reshape(-1), weight=w)
    assert torch.allclose(loss, ref, atol=1e-6)
    # 非均衡权重下必须不同于不加权 CE
    ref_unweighted = F.cross_entropy(logits.reshape(-1, 2), labels.reshape(-1))
    assert not torch.allclose(loss, ref_unweighted)


def test_precomputed_weights_are_used():
    torch.manual_seed(1)
    labels = torch.randint(0, NUM_PARTS, (2, 10))
    logits = _random_logits(batch=2, n=10, seed=5)
    w = torch.rand(NUM_PARTS) + 0.5
    loss = SegmentationLoss(num_parts=NUM_PARTS, class_weights=w)(logits, labels)
    ref = F.cross_entropy(
        logits.reshape(-1, NUM_PARTS), labels.reshape(-1), weight=w
    )
    assert torch.allclose(loss, ref, atol=1e-6)


def test_perfect_prediction_near_zero_loss():
    labels = torch.randint(0, NUM_PARTS, (2, 10))
    one_hot = F.one_hot(labels, NUM_PARTS).float()  # (2,10,C)
    logits = one_hot * 100.0 - 50.0
    loss = SegmentationLoss(num_parts=NUM_PARTS)(logits, labels)
    assert loss.item() < 1e-2


def test_label_smoothing_raises_loss_floor():
    labels = torch.randint(0, NUM_PARTS, (2, 10))
    one_hot = F.one_hot(labels, NUM_PARTS).float()
    logits = one_hot * 100.0 - 50.0
    loss_plain = SegmentationLoss(num_parts=NUM_PARTS)(logits, labels)
    loss_smooth = SegmentationLoss(num_parts=NUM_PARTS, label_smoothing=0.1)(
        logits, labels
    )
    assert loss_smooth.item() > loss_plain.item()
    assert torch.isfinite(loss_smooth)


def test_backward_on_logits():
    logits = _random_logits(batch=2, n=10, seed=7).requires_grad_(True)
    labels = torch.randint(0, NUM_PARTS, (2, 10))
    loss = SegmentationLoss(num_parts=NUM_PARTS)(logits, labels)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


def test_part_count_default_is_shapenetpart_50():
    loss = SegmentationLoss()  # 默认 50 部件
    labels = torch.full((1, 4), PART_NUM - 1)
    logits = _random_logits(batch=1, n=4, c=PART_NUM, seed=9)
    # 零频类占多数，不报错即可
    assert torch.isfinite(loss(logits, labels))


# ---------------------------------------------------------------- head + loss 集成


def test_head_with_loss_end_to_end_backward():
    from vheat3d.segmentation.head import SegmentationHead

    head = SegmentationHead(stage_channels=(64, 128, 256), num_parts=PART_NUM)
    torch.manual_seed(2)
    feats = [
        torch.randn(2, 64, 8, 8, 8),
        torch.randn(2, 128, 4, 4, 4),
        torch.randn(2, 256, 2, 2, 2),
    ]
    points = torch.rand(2, 32, 3)
    labels = torch.randint(0, PART_NUM, (2, 32))
    logits = head(feats, points)
    loss = SegmentationLoss(num_parts=PART_NUM)(logits, labels)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    head_grads = [n for n, p in head.named_parameters() if p.grad is not None]
    assert head_grads, "集成反传后分割头无梯度"
