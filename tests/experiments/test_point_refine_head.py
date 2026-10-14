"""分割头 v2 = 逐点特征细化模块（TDD，先于实现编写）。

约定来源（任务规范）：
  - head v2 = v1 体素分支（三尺度 U-Net，SegmentationHead）不变，
    另加逐点 MLP 分支：每点拼接（归一化 xyz + v1 logits + stage2 特征
    trilinear 采样值）→ 2 层 MLP（hidden 128, GELU）→ 残差修正 logits
    （logits_v2 = logits_v1 + delta）。
  - 新增（细化分支）参数 < 3M。
  - 训练一律 fp32（自定义 Conv3d CUDA 算子 backward 与 fp16 不兼容），
    故反向测试在 fp32 下断言全部梯度有限。

覆盖：
  - SegmentationHeadV2 前向形状 (B, N, num_parts)，fp32 输出有限
  - 细化分支参数量 < 3M（small 通道，num_parts=50），且 v2 相对 v1 的
    参数增量 = 细化分支参数（体素分支与 v1 逐参数同名同量）
  - fp32 反向有限性：头级 + 整模型（tiny 骨干）loss.backward() 全梯度有限
  - 残差通路存在：out_v2 == logits_v1 + delta（逐点恒等式，数值验证）；
    delta 置零后 v2 输出与 v1 头（拷贝体素分支权重）完全一致；
    delta 通路非平凡（扰动后输出改变）
  - VHeat3DSegmentationV2 整模型端到端前向/反向
  - eval_shapenetpart.load_model_from_ckpt 对 head_v2 ckpt 的加载回环
    （训练端 args 格式，strict=True），保证 chain_s_phase 评估步可用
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
    SegmentationHeadV2,
    VHeat3DSegmentation,
    VHeat3DSegmentationV2,
)

SMALL_STAGE_CHANNELS = (128, 256, 512)  # stage2/3/4，对齐 small 骨干
TINY_STAGE_CHANNELS = (64, 128, 256)  # stage2/3/4，对齐 tiny 骨干
REFINE_HIDDEN = 128


def _small_feats(batch=2):
    """small 骨干 stage2/3/4 的多尺度特征形状。"""
    torch.manual_seed(0)
    return [
        torch.randn(batch, 128, 16, 16, 16),  # stage2
        torch.randn(batch, 256, 8, 8, 8),  # stage3
        torch.randn(batch, 512, 4, 4, 4),  # stage4
    ]


def _tiny_backbone_kwargs(grid_size=16):
    return dict(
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


def _v2_full_model():
    torch.manual_seed(11)
    return VHeat3DSegmentationV2(
        num_parts=PART_NUM,
        stage_channels=TINY_STAGE_CHANNELS,
        backbone_kwargs=_tiny_backbone_kwargs(),
    )


# ---------------------------------------------------------------- 形状 / 参数预算


def test_v2_head_output_shape_small_channels():
    head = SegmentationHeadV2(stage_channels=SMALL_STAGE_CHANNELS, num_parts=PART_NUM)
    head.eval()
    with torch.no_grad():
        out = head(_small_feats(batch=2), torch.randn(2, 100, 3))
    assert out.shape == (2, 100, PART_NUM)
    assert torch.isfinite(out).all()


def test_refine_branch_structure():
    """逐点分支 = 2 层 MLP（hidden 128, GELU），输入 = 3 + num_parts + C_stage2。"""
    head = SegmentationHeadV2(stage_channels=SMALL_STAGE_CHANNELS, num_parts=PART_NUM)
    linears = [m for m in head.refine.modules() if isinstance(m, torch.nn.Linear)]
    assert len(linears) == 2, "细化分支必须是 2 层 MLP"
    c2 = SMALL_STAGE_CHANNELS[0]
    assert linears[0].in_features == 3 + PART_NUM + c2
    assert linears[0].out_features == REFINE_HIDDEN
    assert linears[1].in_features == REFINE_HIDDEN
    assert linears[1].out_features == PART_NUM
    gurus = [m for m in head.refine.modules() if isinstance(m, torch.nn.GELU)]
    assert len(gurus) == 1, "两层之间必须有 GELU"


def test_refine_param_budget_under_3m():
    """细化分支新增参数 < 3M，且 v2 相对 v1 的全部参数增量都在细化分支。"""
    head_v2 = SegmentationHeadV2(stage_channels=SMALL_STAGE_CHANNELS, num_parts=PART_NUM)
    head_v1 = SegmentationHead(stage_channels=SMALL_STAGE_CHANNELS, num_parts=PART_NUM)
    n_refine = sum(p.numel() for p in head_v2.refine.parameters())
    assert n_refine < 3_000_000, f"细化分支参数量 {n_refine:,} 超出 3M 预算"
    n_v2 = sum(p.numel() for p in head_v2.parameters())
    n_v1 = sum(p.numel() for p in head_v1.parameters())
    assert n_v2 - n_v1 == n_refine, "v2 相对 v1 的参数增量必须恰为细化分支"
    # 体素分支与 v1 逐参数同名同形状（体素分支同 v1 的结构保证）
    v1_keys = dict(head_v1.named_parameters())
    for name, p in head_v2.named_parameters():
        if not name.startswith("refine."):
            assert name in v1_keys and v1_keys[name].shape == p.shape, name


# ---------------------------------------------------------------- fp32 反向有限性


def test_v2_head_backward_fp32_all_grads_finite():
    head = SegmentationHeadV2(stage_channels=TINY_STAGE_CHANNELS, num_parts=PART_NUM)
    torch.manual_seed(1)
    feats = [
        torch.randn(2, 64, 8, 8, 8, requires_grad=True),
        torch.randn(2, 128, 4, 4, 4, requires_grad=True),
        torch.randn(2, 256, 2, 2, 2, requires_grad=True),
    ]
    points = torch.randn(2, 32, 3)
    labels = torch.randint(0, PART_NUM, (2, 32))
    assert head.refine[-1].weight.dtype == torch.float32
    out = head(feats, points)
    loss = torch.nn.functional.cross_entropy(
        out.reshape(-1, PART_NUM), labels.reshape(-1))
    assert torch.isfinite(loss)
    loss.backward()
    for i, f in enumerate(feats):
        assert f.grad is not None and torch.isfinite(f.grad).all(), f"stage{i} 梯度"
        assert f.grad.abs().sum() > 0, f"stage{i} 特征无梯度"
    for name, p in head.named_parameters():
        assert p.grad is not None, f"参数 {name} 无梯度"
        assert torch.isfinite(p.grad).all(), f"参数 {name} 梯度非有限"
    for name, p in head.refine.named_parameters():
        assert p.grad.abs().sum() > 0, f"细化分支参数 {name} 无有效梯度"


# ---------------------------------------------------------------- 残差通路


def test_residual_path_identity_v2_equals_v1_plus_delta():
    """out_v2 == logits_v1 + delta：用拷贝了体素分支权重的 v1 头独立算 v1 logits，
    再用细化分支显式算 delta，逐点验证残差恒等式。"""
    head_v2 = SegmentationHeadV2(stage_channels=TINY_STAGE_CHANNELS, num_parts=PART_NUM)
    head_v2.eval()
    torch.manual_seed(2)
    feats = [torch.randn(1, 64, 8, 8, 8), torch.randn(1, 128, 4, 4, 4),
             torch.randn(1, 256, 2, 2, 2)]
    points = torch.randn(1, 40, 3)
    with torch.no_grad():
        out_v2 = head_v2(feats, points)
        head_v1 = SegmentationHead(stage_channels=TINY_STAGE_CHANNELS, num_parts=PART_NUM)
        missing, unexpected = head_v1.load_state_dict(
            head_v2.state_dict(), strict=False)
        # v2 的 state_dict 恰好多出 refine 分支的键（体素分支同名同形状）
        assert missing == []
        assert unexpected and all(u.startswith("refine.") for u in unexpected)
        head_v1.eval()  # BN 用 running stats，与 head_v2（eval）口径一致
        logits_v1 = head_v1(feats, points)
        f2 = feats[-3]
        delta = head_v2.refine(head_v2.refine_input(points, logits_v1, f2))
    assert out_v2.shape == logits_v1.shape == delta.shape
    assert torch.allclose(out_v2, logits_v1 + delta, atol=1e-5), (
        "v2 输出必须等于 v1 logits + 细化分支残差 delta")


def test_residual_path_zero_delta_recovers_v1():
    """细化分支末层置零（delta=0）后，v2 输出与 v1 头输出完全一致。"""
    head_v2 = SegmentationHeadV2(stage_channels=TINY_STAGE_CHANNELS, num_parts=PART_NUM)
    head_v2.eval()
    torch.manual_seed(3)
    feats = [torch.randn(1, 64, 8, 8, 8), torch.randn(1, 128, 4, 4, 4),
             torch.randn(1, 256, 2, 2, 2)]
    points = torch.randn(1, 40, 3)
    with torch.no_grad():
        head_v1 = SegmentationHead(stage_channels=TINY_STAGE_CHANNELS, num_parts=PART_NUM)
        missing, unexpected = head_v1.load_state_dict(
            head_v2.state_dict(), strict=False)
        assert missing == []
        assert unexpected and all(u.startswith("refine.") for u in unexpected)
        head_v1.eval()  # BN 用 running stats，与 head_v2（eval）口径一致
        logits_v1 = head_v1(feats, points)
        torch.nn.init.zeros_(head_v2.refine[-1].weight)
        torch.nn.init.zeros_(head_v2.refine[-1].bias)
        out_zeroed = head_v2(feats, points)
    assert torch.allclose(out_zeroed, logits_v1, atol=1e-5), (
        "delta=0 时 v2 必须精确退化为 v1（残差结构）")


def test_residual_delta_is_nontrivial():
    """细化分支默认初始化下 delta 非零：残差通路真实参与前向。"""
    head_v2 = SegmentationHeadV2(stage_channels=TINY_STAGE_CHANNELS, num_parts=PART_NUM)
    head_v2.eval()
    torch.manual_seed(4)
    feats = [torch.randn(1, 64, 8, 8, 8), torch.randn(1, 128, 4, 4, 4),
             torch.randn(1, 256, 2, 2, 2)]
    points = torch.randn(1, 40, 3)
    with torch.no_grad():
        head_v1 = SegmentationHead(stage_channels=TINY_STAGE_CHANNELS, num_parts=PART_NUM)
        head_v1.load_state_dict(head_v2.state_dict(), strict=False)
        head_v1.eval()  # BN 用 running stats，与 head_v2（eval）口径一致
        logits_v1 = head_v1(feats, points)
        out_v2 = head_v2(feats, points)
    assert not torch.allclose(out_v2, logits_v1, atol=1e-5), (
        "细化分支必须对输出产生非零修正（残差通路存在且非平凡）")


# ---------------------------------------------------------------- 整模型


def test_v2_full_model_forward():
    model = _v2_full_model()
    model.eval()
    points = torch.rand(2, 64, 3)
    with torch.no_grad():
        out = model(points)
    assert out.shape == (2, 64, PART_NUM)
    assert torch.isfinite(out).all()


def test_v2_full_model_backward_fp32():
    model = _v2_full_model()
    model.train()
    points = torch.rand(2, 64, 3)
    labels = torch.randint(0, PART_NUM, (2, 64))
    out = model(points)
    loss = torch.nn.functional.cross_entropy(
        out.reshape(-1, PART_NUM), labels.reshape(-1))
    assert torch.isfinite(loss)
    loss.backward()
    refine_grads = [n for n, p in model.head.refine.named_parameters()
                    if p.grad is not None and torch.isfinite(p.grad).all()]
    assert len(refine_grads) == len(list(model.head.refine.parameters())), (
        "细化分支全部参数都必须拿到有限梯度")
    backbone_grads = [n for n, p in model.backbone.named_parameters()
                      if p.grad is not None]
    assert backbone_grads, "骨干无梯度"


def test_v2_relative_to_v1_model_param_delta_is_refine_only():
    v2 = VHeat3DSegmentationV2(
        num_parts=PART_NUM, stage_channels=TINY_STAGE_CHANNELS,
        backbone_kwargs=_tiny_backbone_kwargs())
    v1 = VHeat3DSegmentation(
        num_parts=PART_NUM, stage_channels=TINY_STAGE_CHANNELS,
        backbone_kwargs=_tiny_backbone_kwargs())
    n_refine = sum(p.numel() for p in v2.head.refine.parameters())
    n2 = sum(p.numel() for p in v2.parameters())
    n1 = sum(p.numel() for p in v1.parameters())
    assert n2 - n1 == n_refine < 3_000_000


# ------------------------------------------------- eval 侧 head_v2 ckpt 加载回环


def test_eval_loader_supports_head_v2_ckpt(tmp_path):
    """训练端 {'model','args'} 格式 ckpt 携带 head_v2=True 时，
    eval_shapenetpart.load_model_from_ckpt 必须构建 v2 模型并 strict 加载成功。"""
    from experiments.eval_shapenetpart import load_model_from_ckpt
    from vheat3d.segmentation import VHeat3DSegmentationV2 as V2Exported

    model = V2Exported(
        num_parts=50, stage_channels=(64, 128, 256),
        backbone_kwargs=dict(
            # depths 必须与 build_model_from_config 的 BACKBONE_CONFIGS['tiny'] 一致
            depths=[2, 2, 2, 2], dims=[32, 64, 128, 256],
            grid_size=(8, 8, 8), voxel_mode="gaussian", voxel_sigma=0.05,
            post_norm=False,  # 与 build_model_from_config 的架构一致（BN 路径）
            dropout=0.0, use_bottleneck=False, enable_high_freq_boost=False,
            layer_scale=None,
        ),
    )
    model.eval()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    ckpt_path = str(tmp_path / "best_model.pth")
    torch.save({"model": state,
                "args": {"grid_size": 8, "sigma": 0.05, "backbone": "tiny",
                         "num_parts": 50, "head_v2": True}}, ckpt_path)
    model2, cfg2 = load_model_from_ckpt(ckpt_path, device="cpu")
    assert isinstance(model2, V2Exported)
    assert cfg2.get("head_v2") is True
    for k, v in model2.state_dict().items():
        assert torch.equal(v, state[k]), k


def test_eval_loader_v1_ckpt_still_builds_v1(tmp_path):
    """不带 head_v2 的旧 ckpt 必须仍按 v1 加载（默认行为不变）。"""
    from experiments.eval_shapenetpart import load_model_from_ckpt
    from vheat3d.segmentation import VHeat3DSegmentation as V1Exported

    model = V1Exported(
        num_parts=50, stage_channels=(64, 128, 256),
        backbone_kwargs=dict(
            depths=[2, 2, 2, 2], dims=[32, 64, 128, 256],
            grid_size=(8, 8, 8), voxel_mode="gaussian", voxel_sigma=0.05,
            post_norm=False,  # 与 build_model_from_config 的架构一致（BN 路径）
            dropout=0.0, use_bottleneck=False, enable_high_freq_boost=False,
            layer_scale=None,
        ),
    )
    ckpt_path = str(tmp_path / "best_model.pth")
    torch.save({"model": model.state_dict(),
                "args": {"grid_size": 8, "sigma": 0.05, "backbone": "tiny",
                         "num_parts": 50}}, ckpt_path)
    model2, cfg2 = load_model_from_ckpt(ckpt_path, device="cpu")
    assert isinstance(model2, V1Exported)
    assert not cfg2.get("head_v2", False)
