"""ScanObjectNN 数据转换与训练/评估入口参数化测试。

契约（主控裁决，2026-09-24）：采用官方主基准 PB_T50_RS（augmentedrot_scale75 变体），
15 类（标签 0-14）：
  data/scanobjectnn_train_points.npy (11416, 1024, 3) float32
  data/scanobjectnn_train_labels.npy (11416,)         int64，取值 0-14
  data/scanobjectnn_test_points.npy  (2882, 1024, 3)  float32
  data/scanobjectnn_test_labels.npy  (2882,)          int64

2048 点 -> 1024 点逐样本无放回随机下采样（seed=0，确定性）。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

N_TRAIN_EXPECTED = 11416
N_TEST_EXPECTED = 2882
NUM_POINTS = 1024
N_CLASSES = 15  # 标签取值 0-14

REAL_TRAIN_PTS = ROOT / "data" / "scanobjectnn_train_points.npy"
REAL_TRAIN_LBL = ROOT / "data" / "scanobjectnn_train_labels.npy"
REAL_TEST_PTS = ROOT / "data" / "scanobjectnn_test_points.npy"
REAL_TEST_LBL = ROOT / "data" / "scanobjectnn_test_labels.npy"


# ---------------------------------------------------------------- 合成 h5 夹具

def _write_synth_h5(path, n, n_cls=15, channels=6, seed=0):
    """写一个微型 ScanObjectNN 风格 h5（data/label/mask），用于离线单测。"""
    import h5py

    rng = np.random.RandomState(seed)
    pts = (rng.randn(n, 2048, channels) * 0.1).astype(np.float32)
    lbls = rng.randint(0, n_cls, size=n).astype(np.int32)
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=pts)
        f.create_dataset("label", data=lbls)
        f.create_dataset("mask", data=np.zeros((n, 2048), dtype=np.int32))
    return pts, lbls


@pytest.fixture()
def synth_h5(tmp_path):
    train_h5 = tmp_path / "train.h5"
    test_h5 = tmp_path / "test.h5"
    train = _write_synth_h5(train_h5, n=7, seed=1)
    test = _write_synth_h5(test_h5, n=5, seed=2)
    return {"train_h5": train_h5, "test_h5": test_h5,
            "train": train, "test": test}


# ---------------------------------------------------------------- 转换函数单测

def test_convert_shapes_dtypes_labels(synth_h5, tmp_path):
    from data.scanobjectnn import convert_scanobjectnn

    out = convert_scanobjectnn(synth_h5["train_h5"], synth_h5["test_h5"],
                               out_dir=tmp_path)
    pts = np.load(out["train_points"])
    lbls = np.load(out["train_labels"])
    assert pts.shape == (7, NUM_POINTS, 3)
    assert pts.dtype == np.float32
    assert lbls.shape == (7,)
    assert lbls.dtype == np.int64
    assert lbls.min() >= 0 and lbls.max() <= N_CLASSES - 1
    # 标签必须原样保留
    np.testing.assert_array_equal(lbls, synth_h5["train"][1].astype(np.int64))

    tpts = np.load(out["test_points"])
    tlbls = np.load(out["test_labels"])
    assert tpts.shape == (5, NUM_POINTS, 3)
    assert tlbls.shape == (5,)
    np.testing.assert_array_equal(tlbls, synth_h5["test"][1].astype(np.int64))


def test_convert_takes_xyz_only_from_6ch(synth_h5, tmp_path):
    """h5 是 6 通道（xyz+法线）时只取前 3 通道：输出的每个点必须能在输入前 3 通道中找到。"""
    from data.scanobjectnn import convert_scanobjectnn

    out = convert_scanobjectnn(synth_h5["train_h5"], synth_h5["test_h5"],
                               out_dir=tmp_path, normalize=False)
    pts = np.load(out["train_points"])
    raw = synth_h5["train"][0][:, :, :3]  # (7, 2048, 3)
    for i in range(7):
        src = raw[i]  # (2048, 3)
        for p in pts[i]:
            d = np.abs(src - p).max(axis=1)
            assert d.min() < 1e-6, f"sample {i}: point not found in source xyz"


def test_downsample_is_subset_and_unique():
    from data.scanobjectnn import downsample_points

    pts = np.random.RandomState(3).randn(4, 2048, 3).astype(np.float32)
    out = downsample_points(pts, num_points=NUM_POINTS, seed=0)
    assert out.shape == (4, NUM_POINTS, 3)
    for i in range(4):
        # 每行都来自原 2048 点（无放回 => 无重复行）
        rows = {tuple(np.round(pts[i][j], 6)) for j in range(2048)}
        got = {tuple(np.round(out[i][j], 6)) for j in range(NUM_POINTS)}
        assert len(got) == NUM_POINTS
        assert got.issubset(rows)


def test_downsample_deterministic_seed0():
    from data.scanobjectnn import downsample_points

    pts = np.random.RandomState(4).randn(3, 2048, 3).astype(np.float32)
    a = downsample_points(pts, num_points=NUM_POINTS, seed=0)
    b = downsample_points(pts, num_points=NUM_POINTS, seed=0)
    np.testing.assert_array_equal(a, b)


def test_downsample_too_many_points_raises():
    from data.scanobjectnn import downsample_points

    pts = np.zeros((1, 2048, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        downsample_points(pts, num_points=2049, seed=0)


def test_convert_normalizes_like_modelnet40(synth_h5, tmp_path):
    """与 ModelNet40 转换一致：逐样本质心归零 + 最大范数归一（默认开）。"""
    from data.scanobjectnn import convert_scanobjectnn

    out = convert_scanobjectnn(synth_h5["train_h5"], synth_h5["test_h5"],
                               out_dir=tmp_path, normalize=True)
    pts = np.load(out["train_points"])
    centroid = pts.mean(axis=1)
    np.testing.assert_allclose(centroid, 0.0, atol=1e-5)
    norms = np.linalg.norm(pts, axis=2).max(axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)


def test_convert_reproducible(tmp_path, synth_h5):
    from data.scanobjectnn import convert_scanobjectnn

    out1 = convert_scanobjectnn(synth_h5["train_h5"], synth_h5["test_h5"],
                                out_dir=tmp_path / "a")
    out2 = convert_scanobjectnn(synth_h5["train_h5"], synth_h5["test_h5"],
                                out_dir=tmp_path / "b")
    for k in out1:
        np.testing.assert_array_equal(np.load(out1[k]), np.load(out2[k]))


# ---------------------------------------------------------------- 真实数据集成

@pytest.mark.skipif(not REAL_TRAIN_PTS.exists(), reason="真实 npy 尚未转换")
def test_real_train_npy_contract():
    pts = np.load(REAL_TRAIN_PTS)
    lbls = np.load(REAL_TRAIN_LBL)
    assert pts.shape == (N_TRAIN_EXPECTED, NUM_POINTS, 3)
    assert pts.dtype == np.float32
    assert np.isfinite(pts).all()
    assert lbls.shape == (N_TRAIN_EXPECTED,)
    assert lbls.dtype == np.int64
    assert lbls.min() == 0 and lbls.max() == N_CLASSES - 1
    # 15 类全部出现（PB_T50_RS 官方口径）
    assert len(np.unique(lbls)) == N_CLASSES


@pytest.mark.skipif(not REAL_TEST_PTS.exists(), reason="真实 npy 尚未转换")
def test_real_test_npy_contract():
    pts = np.load(REAL_TEST_PTS)
    lbls = np.load(REAL_TEST_LBL)
    assert pts.shape == (N_TEST_EXPECTED, NUM_POINTS, 3)
    assert pts.dtype == np.float32
    assert np.isfinite(pts).all()
    assert lbls.shape == (N_TEST_EXPECTED,)
    assert lbls.dtype == np.int64
    assert lbls.min() >= 0 and lbls.max() <= N_CLASSES - 1
    assert len(np.unique(lbls)) == N_CLASSES


# ---------------------------------------- train_fields_scaled.py 新增 CLI 参数

def test_train_data_path_flags_default_keeps_modelnet40():
    """默认值必须保持原行为（指向 modelnet40 npy）。"""
    from train_fields_scaled import build_arg_parser

    args = build_arg_parser().parse_args([])
    assert args.train_points == "./data/modelnet40_train_points.npy"
    assert args.train_labels == "./data/modelnet40_train_labels.npy"
    assert args.test_points == "./data/modelnet40_test_points.npy"
    assert args.test_labels == "./data/modelnet40_test_labels.npy"
    assert args.num_classes == 40  # 默认不改语义


def test_train_data_path_flags_point_to_scanobjectnn():
    from train_fields_scaled import build_arg_parser

    args = build_arg_parser().parse_args([
        "--train_points", "./data/scanobjectnn_train_points.npy",
        "--train_labels", "./data/scanobjectnn_train_labels.npy",
        "--test_points", "./data/scanobjectnn_test_points.npy",
        "--test_labels", "./data/scanobjectnn_test_labels.npy",
        "--num_classes", "15",
    ])
    assert args.train_points.endswith("scanobjectnn_train_points.npy")
    assert args.test_labels.endswith("scanobjectnn_test_labels.npy")
    assert args.num_classes == 15


def test_num_classes_flows_into_model_kwargs():
    from train_fields_scaled import build_arg_parser, model_kwargs_from_args

    kw = model_kwargs_from_args(build_arg_parser().parse_args(
        ["--num_classes", "15"]))
    assert kw["num_classes"] == 15
    kw0 = model_kwargs_from_args(build_arg_parser().parse_args([]))
    assert kw0["num_classes"] == 40


def test_create_model_signature_has_num_classes_default40():
    import inspect

    from train_fields_scaled import create_model

    sig = inspect.signature(create_model)
    assert "num_classes" in sig.parameters
    assert sig.parameters["num_classes"].default == 40


# ---------------------------------------------------- eval 侧 num_classes 支持

def test_eval_parser_num_classes_default_and_override():
    from experiments.eval_robustness import build_parser

    args = build_parser().parse_args(["--out", "/tmp/unused.json"])
    assert args.num_classes == 40
    args = build_parser().parse_args(
        ["--out", "/tmp/unused.json", "--num-classes", "15"])
    assert args.num_classes == 15


def test_common_build_model_signature_has_num_classes():
    import inspect

    from experiments.common import build_model

    sig = inspect.signature(build_model)
    assert "num_classes" in sig.parameters
    assert sig.parameters["num_classes"].default == 40


@pytest.mark.skipif(not __import__("torch").cuda.is_available(),
                    reason="需要 CUDA")
def test_build_model_num_classes_15_head():
    import torch

    from experiments.common import build_model

    model = build_model(grid_size=8, backbone="tiny", num_classes=15,
                        device="cuda")
    head = [m for m in model.modules() if isinstance(m, torch.nn.Linear)][-1]
    assert head.out_features == 15
