"""experiments/eval_tta_sonn.py 小样自证：低通 hook、logits 平均、端到端 JSON。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import torch
from torch import nn

from experiments.eval_robustness import field_lowpass_tensor
from experiments.eval_tta_sonn import (
    VoxelFieldLowPass,
    build_parser,
    forward_tta_logits,
    voxel_lowpass,
)


class _VoxStub(nn.Module):
    """模拟 SparseVoxelization 的返回签名 (field, mask)。"""

    def forward(self, x):
        return x, None


class FieldModel(nn.Module):
    """model(x) 恒等返回体素场本身，便于数值对拍。"""

    def __init__(self):
        super().__init__()
        self.voxelization = _VoxStub()

    def forward(self, x):
        f, _ = self.voxelization(x)
        return f


def test_voxel_lowpass_hook_attenuates_high_freq():
    x = torch.randn(2, 1, 8, 8, 8)
    m = FieldModel()
    with voxel_lowpass(m, 0.25):
        lp = m(x)
    assert torch.allclose(lp, field_lowpass_tensor(x, 0.25), atol=1e-6)
    # 低通应削减高频能量
    checker = torch.zeros(1, 1, 8, 8, 8)
    checker[..., ::2] = 1.0
    checker[..., 1::2] = -1.0
    with voxel_lowpass(m, 0.25):
        lp_checker = m(checker)
    assert lp_checker.abs().mean() < 0.3 * checker.abs().mean()


def test_voxel_lowpass_remove_restores_identity():
    x = torch.randn(1, 1, 8, 8, 8)
    m = FieldModel()
    handle = VoxelFieldLowPass(m, 0.25)
    handle.remove()
    assert torch.equal(m(x), x)


def test_forward_tta_logits_is_mean_of_two_views():
    torch.manual_seed(0)
    x = torch.randn(3, 2, 8, 8, 8)
    m = FieldModel()
    r = 0.5
    tta = forward_tta_logits(m, x, lowpass_r=r)
    expected = (x + field_lowpass_tensor(x, r)) / 2.0
    assert torch.allclose(tta, expected, atol=1e-6)


def test_forward_tta_logits_no_lowpass_is_identity():
    x = torch.randn(2, 1, 8, 8, 8)
    m = FieldModel()
    for r in (None, 1.0):
        assert torch.equal(forward_tta_logits(m, x, lowpass_r=r), x)


def test_parser_defaults_are_scanobjectnn():
    args = build_parser().parse_args(["--out", "/tmp/unused.json"])
    assert args.num_classes == 15
    assert "scanobjectnn" in args.data_pts
    assert "scanobjectnn" in args.data_lbl
    assert args.grid == 32 and args.backbone == "small"
    assert args.batch_size == 8 and args.lowpass == 0.5
    assert args.ckpt is None and args.allow_random_weights is False


def test_rejects_bad_lowpass_cutoff():
    with pytest.raises(ValueError):
        VoxelFieldLowPass(FieldModel(), 1.5)


class _StubVox(nn.Module):
    """体素场桩：(B,3,8,8,8)，3 个通道直接当 3 类 logits。

    通道 0 为纯直流（常数 1），DCT 低通对它恒等 → 三个口径 acc 必须一致。
    """

    def forward(self, x):
        g = torch.zeros(x.shape[0], 3, 8, 8, 8, device=x.device, dtype=x.dtype)
        g[:, 0] = 1.0
        return g, None


class _StubModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.voxelization = _StubVox()

    def forward(self, x):
        f, _ = self.voxelization(x)
        return f.mean(dim=(-3, -2, -1))  # (B, C) logits


def test_run_writes_structured_json(tmp_path, monkeypatch):
    """桩模型端到端（CPU）：验证 run() 的接线与 JSON 结构/数值自洽。"""
    import experiments.eval_tta_sonn as tta_mod

    monkeypatch.setattr(tta_mod, "build_model", lambda **kw: _StubModel())
    rs = np.random.RandomState(0)
    pts = (rs.rand(8, 64, 3).astype(np.float32) * 2 - 1)
    lbl = rs.randint(0, 3, size=8).astype(np.int64)
    p_pts, p_lbl = tmp_path / "pts.npy", tmp_path / "lbl.npy"
    np.save(p_pts, pts)
    np.save(p_lbl, lbl)
    out = tmp_path / "tta.json"
    payload = tta_mod.run([
        "--data-pts", str(p_pts), "--data-lbl", str(p_lbl),
        "--num-classes", "3", "--grid", "8", "--backbone", "tiny",
        "--batch-size", "4", "--limit", "8", "--lowpass", "0.5",
        "--allow-random-weights", "--out", str(out),
    ])
    saved = json.loads(out.read_text())
    assert saved == payload
    assert saved["meta"]["n_samples"] == 8
    assert saved["meta"]["lowpass"] == 0.5
    assert saved["meta"]["fp32"] is True
    assert saved["meta"]["num_classes"] == 3
    for key in ("raw", "lowpass", "tta"):
        assert 0.0 <= saved[key]["acc"] <= 1.0
        assert saved[key]["n"] == 8
        # acc 只能是 k/n 网格上的值
        assert abs(saved[key]["acc"] * 8 - round(saved[key]["acc"] * 8)) < 1e-9
    # 桩模型 logits 恒定 → 三个口径应完全一致
    assert saved["raw"]["acc"] == saved["lowpass"]["acc"] == saved["tta"]["acc"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TileConv3d requires CUDA")
def test_run_on_cuda_real_model():
    """真实 tiny 模型 8³ 端到端（在配备 CUDA 的机器上运行）。"""
    import os
    import tempfile

    from experiments.eval_tta_sonn import run

    with tempfile.TemporaryDirectory() as td:
        rs = np.random.RandomState(1)
        np.save(os.path.join(td, "pts.npy"), rs.rand(4, 64, 3).astype(np.float32))
        np.save(os.path.join(td, "lbl.npy"), np.zeros(4, dtype=np.int64))
        payload = run([
            "--data-pts", os.path.join(td, "pts.npy"),
            "--data-lbl", os.path.join(td, "lbl.npy"),
            "--num-classes", "3", "--grid", "8", "--backbone", "tiny",
            "--batch-size", "2", "--allow-random-weights",
            "--out", os.path.join(td, "tta.json"),
        ])
        assert payload["tta"]["n"] == 4
        assert 0.0 <= payload["tta"]["acc"] <= 1.0
