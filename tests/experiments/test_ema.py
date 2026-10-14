"""experiments/ema.py 数值正确性测试（纯 CPU，不依赖网络/数据）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pytest
import torch
from torch import nn

from experiments.ema import ModelEma


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(3, 2)
        self.register_buffer("count", torch.zeros((), dtype=torch.long))


def _mk(weight=None, count=None):
    m = Tiny()
    with torch.no_grad():
        if weight is not None:
            m.lin.weight.copy_(weight)
        if count is not None:
            m.count.fill_(count)
    return m


def test_init_is_exact_copy_eval_no_grad():
    m = _mk(torch.arange(6, dtype=torch.float32).reshape(2, 3))
    ema = ModelEma(m, decay=0.9)
    assert torch.equal(ema.module.lin.weight, m.lin.weight)
    assert not any(p.requires_grad for p in ema.module.parameters())
    assert not ema.module.training
    w0 = ema.module.lin.weight.clone()
    ema.update(m)
    # update 不应影响原模型参数
    assert torch.equal(m.lin.weight, torch.arange(6, dtype=torch.float32).reshape(2, 3))
    # 且 EMA 按公式移动: 0.9*w0 + 0.1*m
    assert torch.allclose(ema.module.lin.weight, 0.9 * w0 + 0.1 * m.lin.weight, atol=1e-6)


def test_constant_series_is_fixed_point():
    # 常数序列是 EMA 的不动点
    m = _mk(torch.full((2, 3), 2.0))
    ema = ModelEma(m, decay=0.9)
    for _ in range(64):
        ema.update(m)
    assert torch.allclose(ema.module.lin.weight, torch.full((2, 3), 2.0), atol=1e-6)


def test_ema_matches_closed_form():
    # 闭式解: ema_n = d^n*w0 + (1-d)*sum_{i=1..n} d^{n-i} * x_i
    torch.manual_seed(0)
    ema = ModelEma(_mk(torch.zeros(2, 3)), decay=0.5)
    seq = [torch.randn(2, 3) for _ in range(6)]
    for x in seq:
        ema.update(_mk(x))
    d, n = 0.5, len(seq)
    expected = (1 - d) * sum(d ** (n - k) * x for k, x in enumerate(seq, start=1))
    assert torch.allclose(ema.module.lin.weight, expected, atol=1e-5)


def test_per_update_decay_override():
    # update(decay=...) 单次覆盖：decay 趋近 0 时 EMA 逼近当前权重
    torch.manual_seed(1)
    x = torch.randn(2, 3)
    ema = ModelEma(_mk(torch.zeros(2, 3)), decay=0.9)
    ema.update(_mk(x), decay=1e-9)
    assert torch.allclose(ema.module.lin.weight, x, atol=1e-6)


def test_non_float_buffer_copied_not_averaged():
    # 整型 buffer（如 num_batches_tracked）必须整体复制，而不是数值平均
    ema = ModelEma(_mk(count=0), decay=0.9)
    ema.update(_mk(count=3))
    assert ema.module.count.dtype == torch.long
    assert int(ema.module.count) == 3
    ema.update(_mk(count=7))
    assert int(ema.module.count) == 7


def test_copy_to_writes_ema_weights_into_model():
    torch.manual_seed(2)
    m_src, m_dst = _mk(torch.randn(2, 3)), _mk(torch.randn(2, 3))
    ema = ModelEma(m_src, decay=0.5)
    ema.copy_to(m_dst)
    assert torch.equal(m_dst.lin.weight, m_src.lin.weight)
    assert torch.equal(m_dst.count, m_src.count)


def test_step_counter():
    ema = ModelEma(_mk(), decay=0.9)
    assert ema.step == 0
    for _ in range(5):
        ema.update(_mk())
    assert ema.step == 5


def test_state_dict_roundtrip():
    m = _mk(torch.randn(2, 3), count=4)
    ema = ModelEma(m, decay=0.75)
    ema.update(m)
    sd = ema.state_dict()
    assert sd["decay"] == 0.75 and sd["step"] == 1
    assert torch.equal(sd["module"]["lin.weight"], ema.module.lin.weight)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5])
def test_invalid_decay_raises(bad):
    with pytest.raises(ValueError):
        ModelEma(_mk(), decay=bad)


def test_ema_converges_toward_drifting_target():
    # 权重从 0 阶跃到 1 后，EMA 单调上升且有界：上界不超过新值
    ema = ModelEma(_mk(torch.zeros(1, 1)), decay=0.9)
    target = _mk(torch.ones(1, 1))
    prev = 0.0
    for _ in range(40):
        ema.update(target)
        cur = float(ema.module.lin.weight.mean())
        assert prev <= cur + 1e-8 <= 1.0 + 1e-8
        prev = cur
    assert abs(prev - 1.0) < 0.05  # 足够步数后收敛到 1
