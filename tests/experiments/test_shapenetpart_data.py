"""ShapeNetPart 数据管线测试（TDD，先于转换编写）。

覆盖：
  - 官方 split 数量：trainval 14,007 / test 2,874
    （官方列表 train 12,137 + val 1,870 合并 = 14,007；任务书写的 14,006
      与官方列表实际条目数差 1，以官方列表为准）
  - 缓存形状与 dtype：points (N,2048,3) float32 / labels (N,2048) int64
  - 标签范围 0-49（50 个部件类别）
  - 点与标签逐点对齐：用相同确定性采样流复现单形状管线，与缓存逐点比对；
    并用与实现独立的暴力最近邻在原始坐标系重算回填标签
  - 单位球归一化：质心≈0，最大半径≈1
  - 最近邻回填函数的单测（含放回重复采样路径）
"""

import os

import numpy as np
import pytest

from data.shapenetpart import (
    DEFAULT_ROOT,
    NUM_POINTS,
    PART_NUM,
    load_split_file_lists,
    nearest_neighbor_labels,
    normalize_unit_sphere,
    parse_pts_file,
    sample_and_backfill,
    shape_rng,
)

# <repo>/data/shapenetpart/shapenetcore_partanno_segmentation_benchmark_v0_normal
# -> <repo>/data
DATA_DIR = os.path.dirname(os.path.dirname(DEFAULT_ROOT))

TRAIN_EXPECTED = 14007  # 官方 train 12,137 + val 1,870（trainval 协议）
TEST_EXPECTED = 2874

TRAIN_FILES = "shapenetpart_train_points.npy"
TRAIN_LABELS = "shapenetpart_train_labels.npy"
TEST_FILES = "shapenetpart_test_points.npy"
TEST_LABELS = "shapenetpart_test_labels.npy"


def _load_points(split):
    name = TRAIN_FILES if split == "train" else TEST_FILES
    return np.load(os.path.join(DATA_DIR, name), mmap_mode="r")


def _load_labels(split):
    name = TRAIN_LABELS if split == "train" else TEST_LABELS
    return np.load(os.path.join(DATA_DIR, name), mmap_mode="r")


def _replay_shape(split, index):
    """用与转换脚本完全相同的方式（shape_rng(seed=0, index)）复现单个形状，
    返回 (raw_points, raw_seg, 未归一化采样点, 回填标签, 归一化采样点)。"""
    path = load_split_file_lists(DEFAULT_ROOT, split)[index]
    raw_points, raw_seg = parse_pts_file(path)
    sampled, labels = sample_and_backfill(
        raw_points, raw_seg, NUM_POINTS, shape_rng(0, index))
    return raw_points, raw_seg, sampled, labels, normalize_unit_sphere(sampled)


def test_split_counts_from_official_lists():
    train_paths = load_split_file_lists(DEFAULT_ROOT, "train")
    test_paths = load_split_file_lists(DEFAULT_ROOT, "test")
    assert len(train_paths) == TRAIN_EXPECTED
    assert len(test_paths) == TEST_EXPECTED
    for p in train_paths + test_paths:
        assert os.path.isfile(p), "split 列表引用的文件缺失: %s" % p


def test_cached_shapes_and_dtypes():
    for split, n_expected in (("train", TRAIN_EXPECTED), ("test", TEST_EXPECTED)):
        points = _load_points(split)
        labels = _load_labels(split)
        assert points.shape == (n_expected, NUM_POINTS, 3)
        assert labels.shape == (n_expected, NUM_POINTS)
        assert points.dtype == np.float32
        assert labels.dtype == np.int64
        assert np.isfinite(np.asarray(points)).all()


def test_labels_in_part_range():
    for split in ("train", "test"):
        labels = _load_labels(split)
        assert int(labels.min()) >= 0
        assert int(labels.max()) < PART_NUM


def test_unit_sphere_normalization():
    # 全量向量化检查：逐样本质心≈0，逐样本最大半径≈1
    for split in ("train", "test"):
        points = np.asarray(_load_points(split), dtype=np.float32)
        centroid = points.mean(axis=1)
        assert np.abs(centroid).max() < 1e-4
        radius = np.sqrt((points ** 2).sum(axis=2)).max(axis=1)
        assert np.abs(radius - 1.0).max() < 1e-3


def test_point_label_alignment_with_raw_files():
    # 抽查 train/test 首中尾样本：
    #  (a) 复现管线（相同确定性采样流）的归一化点/标签必须与缓存逐点一致；
    #  (b) 复现出的未归一化采样点，用与实现独立的暴力最近邻在原始点集重算
    #      标签，必须与缓存标签逐点一致（点-标签对齐）。
    checks = {"train": [0, TRAIN_EXPECTED // 2, TRAIN_EXPECTED - 1],
              "test": [0, TEST_EXPECTED // 2, TEST_EXPECTED - 1]}
    for split, indices in checks.items():
        points = np.asarray(_load_points(split))
        labels = np.asarray(_load_labels(split))
        for i in indices:
            raw_points, raw_seg, sampled, sampled_labels, sampled_norm = \
                _replay_shape(split, i)
            # (a) 复现结果 == 缓存
            assert np.allclose(sampled_norm.astype(np.float32), points[i],
                               atol=1e-6), "%s[%d] 复现点与缓存不一致" % (split, i)
            assert (sampled_labels == labels[i]).all(), (
                "%s[%d] 复现标签与缓存不一致" % (split, i))
            # (b) 独立暴力最近邻（原始坐标系，逐行距离取 argmin）
            pred = np.empty(NUM_POINTS, dtype=np.int64)
            chunk = 512
            for s in range(0, NUM_POINTS, chunk):
                block = sampled[s:s + chunk]
                d = np.linalg.norm(block[:, None, :] - raw_points[None, :, :],
                                   axis=2)
                pred[s:s + chunk] = raw_seg[np.argmin(d, axis=1)]
            assert (pred == labels[i]).all(), (
                "%s[%d] 独立最近邻标签与缓存不一致" % (split, i))


def test_cached_points_are_subset_of_raw_when_possible():
    # 采样点应来自原始点集：复现未归一化采样点，逐点必须在原始点集中找到
    # 精确重合项（距离 0），验证"采样"而非"重造"。
    split = "test"
    paths = load_split_file_lists(DEFAULT_ROOT, split)
    i = 5
    raw_points, raw_seg = parse_pts_file(paths[i])
    if raw_points.shape[0] < NUM_POINTS:
        pytest.skip("原始点数不足 2048，放回采样不做子集校验")
    sampled, _ = sample_and_backfill(raw_points, raw_seg, NUM_POINTS,
                                     shape_rng(0, i))
    max_min_d = 0.0
    chunk = 512
    for s in range(0, NUM_POINTS, chunk):
        block = sampled[s:s + chunk]
        d = np.linalg.norm(block[:, None, :] - raw_points[None, :, :], axis=2)
        max_min_d = max(max_min_d, float(d.min(axis=1).max()))
    assert max_min_d < 1e-9, "采样点不在原始点集中 (max min-dist=%g)" % max_min_d


def test_nearest_neighbor_labels_unit():
    rng = np.random.RandomState(0)
    orig = rng.rand(500, 3)
    orig_labels = rng.randint(0, PART_NUM, size=500)
    # 1) 采样为原始点子集时，最近邻回填 == 自身标签
    idx = rng.choice(500, 300, replace=False)
    got = nearest_neighbor_labels(orig[idx], orig, orig_labels)
    assert (got == orig_labels[idx]).all()
    # 2) 放回重复采样（n < num_points 路径）
    idx_rep = rng.choice(100, 300, replace=True)
    got_rep = nearest_neighbor_labels(orig[idx_rep], orig, orig_labels)
    assert (got_rep == orig_labels[idx_rep]).all()
    # 3) 对采样点加入微小扰动后，标签仍应取到最近原始点
    pert = orig[idx] + 1e-6 * rng.randn(300, 3)
    got_pert = nearest_neighbor_labels(pert, orig, orig_labels)
    assert (got_pert == orig_labels[idx]).all()


def test_sample_and_backfill_shapes():
    rng = np.random.RandomState(1)
    points = rng.rand(534, 3)  # 最少点数场景（实测 534）
    seg = rng.randint(0, PART_NUM, size=534)
    sampled, labels = sample_and_backfill(points, seg, NUM_POINTS, rng)
    assert sampled.shape == (NUM_POINTS, 3)
    assert labels.shape == (NUM_POINTS,)
    assert labels.dtype == np.int64
    assert int(labels.min()) >= 0 and int(labels.max()) < PART_NUM
