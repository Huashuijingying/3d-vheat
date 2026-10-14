"""ShapeNetPart / ShapeNet-C 评估侧指标口径测试（TDD，先于实现编写）。

覆盖：
  - instance mIoU 口径：逐形状对 GT 中出现的部件类算 IoU（与
    train_shapenetpart.evaluate_seg 的逐形状口径一致），已知答案手工验证
  - class mIoU 口径：16 个形状大类，类内形状 IoU 均值再对类取均值
    （PointNet/PointNet++ 论文的 class mIoU 口径），用类数不均衡的
    构造用例验证与 instance 口径可区分
  - part mIoU（全局逐部件累计交并比，第三口径，供与训练日志对照）
  - SEG_CLASSES 16 类部件区间表：结构完整性（不重不漏盖满 0-49）
    + 用原始 v0_normal 数据实测校验（类别来自官方 test 列表 + synsetoffset 映射）
  - ckpt 契约：build_model_from_config / load_model_from_ckpt 支持
    {"model", "config"} 契约格式与训练端 {"model", "args"} 格式
  - ShapeNet-C mCE/RmCE 公式：已知答案 + 归一来源标注
  - GPU 端到端冒烟：随机初始化权重跑通 eval_shapenetpart.run
"""

import json
import os

import numpy as np
import pytest
import torch

from experiments.eval_shapenetpart import (
    DEFAULT_RAW_ROOT,
    SEG_CLASSES,
    build_model_from_config,
    load_model_from_ckpt,
    load_test_categories,
    part_miou_global,
    shape_ious,
    summarize_metrics,
)
from experiments.eval_shapenetc import (
    MCE_DEFINITION,
    POINTNETPP_REF_ERROR,
    mce_approx,
    rmce,
)

TEST_EXPECTED = 2874


# ---------------------------------------------------------------------------
# instance mIoU（逐形状口径）
# ---------------------------------------------------------------------------
def test_shape_iou_hand_computed_single_shape():
    # 完美预测：所有 GT 部件 IoU=1.0
    gt = np.array([[0, 0, 1, 1]])
    assert shape_ious(gt.copy(), gt) == pytest.approx([1.0])
    # 部件0: I=0, U=2 -> 0.0（全被预测成部件1）
    # 部件1: I=2, U=4（预测在 GT=0 的两点也是 1，进入并集）-> 0.5；均值 0.25
    pred = np.array([[1, 1, 1, 1]])
    assert shape_ious(pred, gt) == pytest.approx([0.25])
    # 部件0: I=2, U=3（位置3 的预测 0 并入并集）-> 2/3
    # 部件1: I=1, U=2 -> 0.5；均值 7/12
    pred = np.array([[0, 0, 1, 0]])
    assert shape_ious(pred, gt) == pytest.approx([7.0 / 12.0])
    # 预测在 GT=0 的位置冒出部件1 会进入部件1 的并集：
    # 部件0: I=1, U=2 -> 0.5；部件1: I=2, U=3 -> 2/3；均值 7/12
    pred = np.array([[0, 1, 1, 1]])
    assert shape_ious(pred, gt) == pytest.approx(7.0 / 12.0)


def test_shape_iou_ignores_parts_absent_in_gt():
    # GT 全为部件0、预测全为部件1：部件1 不在 GT 中出现，不进入均值
    # -> 唯一计分的部件0 IoU = 0（不是 0.5，区别于 U==0 记 1 的全类口径）
    gt = np.array([[0, 0, 0, 0]])
    pred = np.array([[1, 1, 1, 1]])
    assert shape_ious(pred, gt) == pytest.approx([0.0])

    # 部件0: I=1, U=4（gt 全为 0）-> 1/4
    pred = np.array([[0, 1, 1, 1]])
    assert shape_ious(pred, gt) == pytest.approx([0.25])


def test_shape_iou_multiple_shapes_is_mean_over_shapes():
    # 形状0 IoU=7/12，形状1（完美）IoU=1.0
    gt = np.array([[0, 0, 1, 1], [5, 5, 5, 5]])
    pred = np.array([[0, 1, 1, 1], [5, 5, 5, 5]])
    assert shape_ious(pred, gt) == pytest.approx([7.0 / 12.0, 1.0])


def test_shape_iou_empty_batch():
    gt = np.zeros((0, 4), dtype=np.int64)
    pred = np.zeros((0, 4), dtype=np.int64)
    assert shape_ious(pred, gt).shape == (0,)


# ---------------------------------------------------------------------------
# 双口径汇总：instance vs class（16 类）
# ---------------------------------------------------------------------------
def test_summarize_class_miou_grouping_differs_from_instance():
    # Airplane 1 个形状 IoU=0.5；Chair 3 个形状 IoU=1.0
    # instance = (0.5 + 1 + 1 + 1) / 4 = 0.875
    # class    = (0.5 + 1.0) / 2 = 0.75（类均衡，与 instance 可区分）
    gt = np.array([
        [0, 0],       # Airplane 部件
        [12, 12],     # Chair 部件
        [12, 13],
        [14, 15],
    ])
    pred = np.array([
        [0, 1],       # IoU: I=1, U=2 -> 0.5
        [12, 12],
        [12, 13],
        [14, 15],
    ])
    categories = ["Airplane", "Chair", "Chair", "Chair"]
    out = summarize_metrics(pred, gt, categories)
    assert out["instance_miou"] == pytest.approx(0.875)
    assert out["class_miou"] == pytest.approx(0.75)
    assert out["per_category"]["Airplane"] == pytest.approx(0.5)
    assert out["per_category"]["Chair"] == pytest.approx(1.0)
    assert out["n_shapes_per_category"] == {"Airplane": 1, "Chair": 3}


def test_summarize_perfect_prediction_is_one_everywhere():
    gt = np.array([[0, 1, 2, 3], [8, 9, 8, 9]])
    out = summarize_metrics(gt.copy(), gt, ["Airplane", "Car"])
    assert out["instance_miou"] == pytest.approx(1.0)
    assert out["class_miou"] == pytest.approx(1.0)
    assert out["part_miou_global"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# part mIoU（全局逐部件累计口径）
# ---------------------------------------------------------------------------
def test_part_miou_global_accumulates_across_shapes():
    # 部件0: 形状0 I=1,U=2 + 形状1 I=4,U=4 -> 5/6
    # 部件1: 形状0 I=2,U=3 -> 2/3；全局均值 = (5/6 + 2/3)/2 = 0.75
    gt = np.array([[0, 0, 1, 1], [0, 0, 0, 0]])
    pred = np.array([[0, 1, 1, 1], [0, 0, 0, 0]])
    assert part_miou_global(pred, gt) == pytest.approx(0.75)


def test_part_miou_global_excludes_classes_never_present():
    gt = np.array([[0, 0]])
    pred = np.array([[0, 1]])
    # 部件0: I=1,U=2 -> 0.5；部件1 只在预测中出现（U>0 且 I=0）-> 计 0
    # 部件49 从未出现 -> 不计；均值 = 0.25
    assert part_miou_global(pred, gt) == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# SEG_CLASSES 表与真实数据的类别映射
# ---------------------------------------------------------------------------
def test_seg_classes_table_covers_all_50_parts_disjointly():
    assert len(SEG_CLASSES) == 16
    all_parts = sorted(p for parts in SEG_CLASSES.values() for p in parts)
    assert all_parts == list(range(50))


def test_load_test_categories_matches_real_data():
    """官方 test 列表 + synsetoffset 映射得到的逐形状类别，与 npy 标签的
    每类实测部件集合一致（用数据本身校验 SEG_CLASSES 表）。"""
    labels_path = os.path.join(os.path.dirname(os.path.dirname(DEFAULT_RAW_ROOT)),
                               "shapenetpart_test_labels.npy")
    if not (os.path.isdir(DEFAULT_RAW_ROOT) and os.path.exists(labels_path)):
        pytest.skip("shapenetpart 原始数据/缓存不在位")
    categories = load_test_categories()
    assert len(categories) == TEST_EXPECTED

    labels = np.load(labels_path)
    observed = {}
    for cat, row in zip(categories, labels):
        observed.setdefault(cat, set()).update(np.unique(row).tolist())
    assert set(observed) == set(SEG_CLASSES)
    for cat, parts in observed.items():
        assert parts == set(SEG_CLASSES[cat]), cat


# ---------------------------------------------------------------------------
# ckpt 契约：从 config 建模 + 加载
# ---------------------------------------------------------------------------
def test_build_model_from_config_and_ckpt_roundtrip(tmp_path):
    config = {"grid_size": 8, "sigma": 0.05, "backbone": "tiny",
              "points": 2048, "num_classes": 50}
    model = build_model_from_config(config, device="cpu")
    model.eval()
    state = {k: v.clone() for k, v in model.state_dict().items()}

    ckpt_path = str(tmp_path / "best_model.pth")
    torch.save({"model": state, "config": config}, ckpt_path)
    model2, cfg2 = load_model_from_ckpt(ckpt_path, device="cpu")
    assert cfg2["grid_size"] == 8 and cfg2["num_classes"] == 50
    assert cfg2["backbone"] == "tiny" and cfg2["sigma"] == 0.05
    for k, v in model2.state_dict().items():
        assert torch.equal(v, state[k]), k


def test_load_model_accepts_trainer_args_format(tmp_path):
    """训练端实际保存 {'model', 'args'}（无 'config' 键），加载器应兼容。"""
    config = {"grid_size": 8, "sigma": 0.05, "backbone": "tiny",
              "points": 2048, "num_classes": 50}
    model = build_model_from_config(config, device="cpu")
    args_like = {"grid_size": 8, "sigma": 0.05, "backbone": "tiny",
                 "num_parts": 50}
    ckpt_path = str(tmp_path / "last_model.pth")
    torch.save({"model": model.state_dict(), "args": args_like}, ckpt_path)
    _, cfg2 = load_model_from_ckpt(ckpt_path, device="cpu")
    assert cfg2["num_classes"] == 50 and cfg2["grid_size"] == 8


def test_model_forward_output_shape_gpu():
    """分割模型前向输出逐点 logits (B, N, num_parts)（需 CUDA）。"""
    if not torch.cuda.is_available():
        pytest.skip("TileConv3d requires CUDA")
    config = {"grid_size": 8, "sigma": 0.05, "backbone": "tiny",
              "points": 64, "num_classes": 50}
    model = build_model_from_config(config, device="cuda").eval()
    pts = torch.rand(2, 64, 3, device="cuda")
    with torch.no_grad():
        out = model(pts)
    assert out.shape == (2, 64, 50)


# ---------------------------------------------------------------------------
# ShapeNet-C：mCE（近似归一）与 RmCE 公式
# ---------------------------------------------------------------------------
def test_mce_approx_known_answer():
    # 单损坏：各 severity mIoU 0.9/0.8 -> 平均误差 0.15；参考误差 0.2 -> CE=0.75
    miou = {"scale": {1: 0.9, 2: 0.8}}
    assert mce_approx(miou, ref_error=0.2) == pytest.approx(0.75)

    # 两损坏均值：(CE_scale=0.75 + CE_jitter=0.5/0.2=2.5) / 2 = 1.625
    miou = {"scale": {1: 0.9, 2: 0.8}, "jitter": {1: 0.5, 2: 0.5}}
    assert mce_approx(miou, ref_error=0.2) == pytest.approx(1.625)


def test_mce_approx_uses_published_pointnetpp_reference_by_default():
    # 来源：Ren et al. PointCloud-C preprint Table 8，PointNet++ 全损坏平均
    # mIoU = 0.857 -> 参考误差 0.143；默认参数必须用它
    assert POINTNETPP_REF_ERROR == pytest.approx(1.0 - 0.857)
    miou = {"scale": {s: 0.857 for s in (1, 2, 3, 4, 5)}}
    assert mce_approx(miou) == pytest.approx(1.0)
    assert "Ren et al." in MCE_DEFINITION["source"]
    assert "Table 8" in MCE_DEFINITION["source"]


def test_rmce_known_answer():
    # 官方 RmCE 形状（clean 自归一）：(0.9 - 0.6) / 0.9 = 1/3
    assert rmce(clean_miou=0.9, corrupt_miou=0.6) == pytest.approx(1.0 / 3.0)
    assert rmce(clean_miou=0.9, corrupt_miou=0.9) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# ShapeNet-C 缺数据的提示
# ---------------------------------------------------------------------------
def test_eval_shapenetc_prompts_generation_when_missing(tmp_path):
    from experiments.eval_shapenetc import build_parser, run

    config = {"grid_size": 8, "sigma": 0.05, "backbone": "tiny",
              "points": 2048, "num_classes": 50}
    model = build_model_from_config(config, device="cpu")
    ckpt_path = str(tmp_path / "best_model.pth")
    torch.save({"model": model.state_dict(), "config": config}, ckpt_path)

    empty_dir = tmp_path / "shapenetc_empty"
    empty_dir.mkdir()
    argv = ["--ckpt", ckpt_path, "--shapenetc_dir", str(empty_dir),
            "--test_points", str(tmp_path / "p.npy"),
            "--test_labels", str(tmp_path / "l.npy"),
            "--out", str(tmp_path / "o.json")]
    build_parser().parse_args(argv)  # 参数本身合法
    with pytest.raises(SystemExit) as excinfo:
        run(argv)
    assert "gen_shapenetc.py" in str(excinfo.value)


# ---------------------------------------------------------------------------
# GPU 端到端：随机初始化权重跑通 eval_shapenetpart.run（管线自证）
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="TileConv3d requires CUDA")
def test_eval_shapenetpart_random_weights_end_to_end(tmp_path):
    from experiments.eval_shapenetpart import run

    rng = np.random.RandomState(0)
    pts = rng.randn(16, 512, 3).astype(np.float32)
    pts /= np.linalg.norm(pts, axis=2, keepdims=True).max(axis=1, keepdims=True)
    lbls = rng.randint(0, 4, size=(16, 512)).astype(np.int64)  # 只用前 4 个部件类
    p_path, l_path = tmp_path / "pts.npy", tmp_path / "lbls.npy"
    np.save(p_path, pts)
    np.save(l_path, lbls)
    out_path = tmp_path / "result.json"

    run([
        "--test_points", str(p_path),
        "--test_labels", str(l_path),
        "--allow-random-weights",
        "--seed", "0",
        "--grid_size", "8",
        "--backbone", "tiny",
        "--batch_size", "4",
        "--device", "cuda",
        "--out", str(out_path),
    ])

    payload = json.loads(out_path.read_text())
    assert payload["n_samples"] == 16
    assert payload["random_init"] is True and payload["checkpoint"] is None
    for key in ("instance_miou", "class_miou", "part_miou_global", "point_acc"):
        assert 0.0 <= payload[key] <= 1.0, key
    assert set(payload["per_category"]) <= set(SEG_CLASSES)
    assert payload["model_config"]["grid_size"] == 8
