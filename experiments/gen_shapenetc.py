#!/usr/bin/env python3
"""
ShapeNet-C 生成脚本：在 ShapeNetPart test 集（2,874 形状 × 2,048 点，单位球归一化）
上生成 7 种损坏 × 5 个 severity（与 ModelNet-C 协议一致）。

损坏定义来源（本次从 GitHub 实际拉取核对，未改动任何既有文件）：
  1) PointCloud-C 官方仓库 ldkong1205/PointCloud-C（build/corrupt_utils.py），
     severity level 0-4 的官方实现逐字移植：corrupt_scale / corrupt_jitter /
     corrupt_rotate / corrupt_dropout_global / corrupt_dropout_local /
     corrupt_add_local。
     本脚本 severity 1-5 映射 level = severity - 1。
     （2026-09-24 契约更正：第 7 项损坏由 occlusion 改为官方 add_local，
       对齐官方 ShapeNet-C 的 7 损坏定义，以便将来与发表数字并表。）
  2) ModelNet40-C 官方仓库 jiachens/ModelNet40-C（data/generate_c.py）的
     gaussian_noise：severity 参数表 [0.01, 0.015, 0.02, 0.025, 0.03]，
     加噪声后 clip 到 [-1, 1] —— 即本脚本的 add_gaussian（对应官方 Add-G）。

输出（npz，不计算 mCE —— 评估脚本 experiments/eval_shapenetc.py 负责）：
  data/shapenetc/shapenetc_<corruption>.npz  键 s1..s5，各 (2874, 2048, 3) float32
  data/shapenetc/index.json                  元数据（标签沿用 shapenetpart_test_labels.npy）

用法：
  env -u PYTHONPATH python experiments/gen_shapenetc.py                # 全量 7 损坏
  env -u PYTHONPATH python experiments/gen_shapenetc.py --corruptions add_local
                                                                       # 只重生成指定损坏
"""

import argparse
import json
import math
import os

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(BASE_DIR, "data")
DEFAULT_OUT_DIR = os.path.join(DEFAULT_DATA_DIR, "shapenetc")

NUM_POINTS = 2048
CORRUPTIONS = ["scale", "rotate", "jitter", "add_gaussian",
               "add_local", "drop_local", "drop_global"]
SEVERITIES = [1, 2, 3, 4, 5]


# ---------------------------------------------------------------------------
# 以下 5 个损坏 + 3 个工具函数逐字移植自
# ldkong1205/PointCloud-C build/corrupt_utils.py（官方 PointCloud-C 定义）
# ---------------------------------------------------------------------------
def _pc_normalize(pc):
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    m = np.max(np.sqrt(np.sum(pc ** 2, axis=1)))
    pc = pc / m
    return pc


def _shuffle_pointcloud(pcd):
    idx = np.random.rand(pcd.shape[0], 1).argsort(axis=0)
    return np.take_along_axis(pcd, idx, axis=0)


def _gen_random_cluster_sizes(num_clusters, total_cluster_size):
    rand_list = np.random.randint(num_clusters, size=total_cluster_size)
    cluster_size_list = [sum(rand_list == i) for i in range(num_clusters)]
    return cluster_size_list


def _sample_points_inside_unit_sphere(number_of_particles):
    """官方 corrupt_utils.py 的 _sample_points_inside_unit_sphere 逐字移植。

    官方 Add-G（球内随机撒 10·(level+1) 点）使用它；本脚本 add_gaussian 采用
    ModelNet40-C 的 gaussian_noise 定义、add_local 不经过此函数，保留以完整
    对照官方实现。
    """
    radius = np.random.uniform(0.0, 1.0, (number_of_particles, 1))
    radius = np.power(radius, 1 / 3)
    costheta = np.random.uniform(-1.0, 1.0, (number_of_particles, 1))
    theta = np.arccos(costheta)
    phi = np.random.uniform(0, 2 * np.pi, (number_of_particles, 1))
    x = radius * np.sin(theta) * np.cos(phi)
    y = radius * np.sin(theta) * np.sin(phi)
    z = radius * np.cos(theta)
    return np.concatenate([x, y, z], axis=1)


def corrupt_scale(pointcloud, level):
    s = [1.6, 1.7, 1.8, 1.9, 2.0][level]
    xyz = np.random.uniform(low=1. / s, high=s, size=[3])
    return _pc_normalize(np.multiply(pointcloud, xyz).astype('float32'))


def corrupt_jitter(pointcloud, level):
    sigma = 0.01 * (level + 1)
    N, C = pointcloud.shape
    pointcloud = pointcloud + sigma * np.random.randn(N, C)
    return pointcloud


def corrupt_rotate(pointcloud, level):
    angle_clip = math.pi / 6
    angle_clip = angle_clip / 5 * (level + 1)
    angles = np.random.uniform(-angle_clip, angle_clip, size=(3))
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(angles[0]), -np.sin(angles[0])],
                   [0, np.sin(angles[0]), np.cos(angles[0])]])
    Ry = np.array([[np.cos(angles[1]), 0, np.sin(angles[1])],
                   [0, 1, 0],
                   [-np.sin(angles[1]), 0, np.cos(angles[1])]])
    Rz = np.array([[np.cos(angles[2]), -np.sin(angles[2]), 0],
                   [np.sin(angles[2]), np.cos(angles[2]), 0],
                   [0, 0, 1]])
    R = np.dot(Rz, np.dot(Ry, Rx))
    return np.dot(pointcloud, R)


def corrupt_dropout_global(pointcloud, level):
    drop_rate = [0.25, 0.375, 0.5, 0.625, 0.75][level]
    num_points = pointcloud.shape[0]
    pointcloud = _shuffle_pointcloud(pointcloud)
    pointcloud = pointcloud[:int(num_points * (1 - drop_rate)), :]
    return pointcloud


def corrupt_dropout_local(pointcloud, level):
    num_points = pointcloud.shape[0]
    total_cluster_size = 100 * (level + 1)
    num_clusters = np.random.randint(1, 8)
    cluster_size_list = _gen_random_cluster_sizes(num_clusters, total_cluster_size)
    for i in range(num_clusters):
        K = cluster_size_list[i]
        pointcloud = _shuffle_pointcloud(pointcloud)
        dist = np.sum((pointcloud - pointcloud[:1, :]) ** 2, axis=1, keepdims=True)
        idx = dist.argsort(axis=0)[::-1, :]
        pointcloud = np.take_along_axis(pointcloud, idx, axis=0)
        num_points -= K
        pointcloud = pointcloud[:num_points, :]
    return pointcloud


# ---------------------------------------------------------------------------
# add_gaussian：移植自 jiachens/ModelNet40-C data/generate_c.py 的 gaussian_noise
# （severity 参数表与 clip 均为官方定义）
# ---------------------------------------------------------------------------
def corrupt_add_gaussian(pointcloud, severity):
    c = [0.01, 0.015, 0.02, 0.025, 0.03][severity - 1]
    jitter = np.random.normal(size=pointcloud.shape) * c
    new_pc = (pointcloud + jitter).astype('float32')
    new_pc = np.clip(new_pc, -1, 1)
    return new_pc


# ---------------------------------------------------------------------------
# add_local：逐字移植自 ldkong1205/PointCloud-C build/corrupt_utils.py 的
# corrupt_add_local（官方 Add-L 定义：随机选锚点，加 σ∈[0.075,0.125] 高斯局部簇，
# 共 100·(level+1) 点，跑出单位球的散点拉回球内；尾部追加原点数+K 点）
# ---------------------------------------------------------------------------
def corrupt_add_local(pointcloud, level):
    """
    Randomly add local clusters to a point cloud
    :param pointcloud: input point cloud
    :param level: severity level
    :return: corrupted point cloud
    """
    num_points = pointcloud.shape[0]
    total_cluster_size = 100 * (level + 1)
    num_clusters = np.random.randint(1, 8)
    cluster_size_list = _gen_random_cluster_sizes(num_clusters, total_cluster_size)
    pointcloud = _shuffle_pointcloud(pointcloud)
    add_pcd = np.zeros_like(pointcloud)
    num_added = 0
    for i in range(num_clusters):
        K = cluster_size_list[i]
        sigma = np.random.uniform(0.075, 0.125)
        add_pcd[num_added:num_added + K, :] = np.copy(pointcloud[i:i + 1, :])
        add_pcd[num_added:num_added + K, :] = add_pcd[num_added:num_added + K, :] + sigma * np.random.randn(
            *add_pcd[num_added:num_added + K, :].shape)
        num_added += K
    assert num_added == total_cluster_size
    dist = np.sum(add_pcd ** 2, axis=1, keepdims=True).repeat(3, axis=1)
    add_pcd[dist > 1] = add_pcd[dist > 1] / dist[dist > 1]  # ensure the added points are inside a unit sphere
    pointcloud = np.concatenate([pointcloud, add_pcd], axis=0)
    pointcloud = pointcloud[:num_points + total_cluster_size]
    return pointcloud


def _resample_to(pc, n):
    """丢弃/新增型损坏后重采样回固定点数（评测协议要求固定输入规模）。

    注意：add_local 是尾部追加 K 点后截到 n+K，直接取前 n 个会把新增点全部
    丢掉，必须随机重采样混合原点与新增点。
    """
    m = pc.shape[0]
    if m >= n:
        idx = np.random.choice(m, n, replace=False)
    else:
        idx = np.random.choice(m, n, replace=True)
    return pc[idx]


# severity 1-5 → 统一入口（level = severity - 1 对应官方 0-4 索引）
_APPLY = {
    "scale": lambda pc, sev: corrupt_scale(pc, sev - 1),
    "rotate": lambda pc, sev: corrupt_rotate(pc, sev - 1),
    "jitter": lambda pc, sev: corrupt_jitter(pc, sev - 1),
    "add_gaussian": lambda pc, sev: corrupt_add_gaussian(pc, sev),
    "add_local": lambda pc, sev: _resample_to(corrupt_add_local(pc, sev - 1), pc.shape[0]),
    "drop_local": lambda pc, sev: _resample_to(corrupt_dropout_local(pc, sev - 1), pc.shape[0]),
    "drop_global": lambda pc, sev: _resample_to(corrupt_dropout_global(pc, sev - 1), pc.shape[0]),
}


def main():
    parser = argparse.ArgumentParser(description="ShapeNet-C 损坏生成（7 损坏 × 5 severity）")
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR,
                        help="shapenetpart 缓存所在目录")
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--splits", type=str, default="test",
                        help="损坏作用的 split（协议固定为 test）")
    parser.add_argument("--corruptions", type=str, default=",".join(CORRUPTIONS),
                        help="要（重）生成的损坏，逗号分隔；未选中的损坏沿用已生成的 npz")
    args = parser.parse_args()

    todo = args.corruptions.split(",")
    unknown = [c for c in todo if c not in CORRUPTIONS]
    if unknown:
        raise SystemExit("未知损坏: %r（可选 %r）" % (unknown, CORRUPTIONS))

    points = np.load(os.path.join(args.data_dir,
                                  "shapenetpart_%s_points.npy" % args.splits))
    n_samples = points.shape[0]
    print("加载 %s: %s" % (args.splits, points.shape))
    os.makedirs(args.out_dir, exist_ok=True)

    files = {}
    for cor in CORRUPTIONS:
        out_path = os.path.join(args.out_dir, "shapenetc_%s.npz" % cor)
        if cor not in todo:
            if not os.path.exists(out_path):
                raise SystemExit("损坏 %s 未选中且已生成文件缺失: %s" % (cor, out_path))
            files[cor] = os.path.basename(out_path)
            continue
        arrays = {}
        for sev in SEVERITIES:
            np.random.seed(args.seed)  # 每个 (损坏, severity) 独立可复现
            corrupted = np.stack(
                [_APPLY[cor](points[i].astype(np.float64), sev)
                 for i in range(n_samples)], axis=0).astype(np.float32)
            assert corrupted.shape == (n_samples, NUM_POINTS, 3), corrupted.shape
            assert np.isfinite(corrupted).all()
            arrays["s%d" % sev] = corrupted
            print("  %s severity %d 完成 %s" % (cor, sev, corrupted.shape), flush=True)
        np.savez(out_path, **arrays)
        files[cor] = os.path.basename(out_path)

    index = {
        "dataset": "shapenetc",
        "source_split": args.splits,
        "source_points": "data/shapenetpart_%s_points.npy" % args.splits,
        "source_labels": "data/shapenetpart_%s_labels.npy" % args.splits,
        "num_samples": int(n_samples),
        "num_points": NUM_POINTS,
        "corruptions": CORRUPTIONS,
        "severities": SEVERITIES,
        "seed": args.seed,
        "files": files,
        "npz_keys": ["s%d" % sev for sev in SEVERITIES],
        "definition_sources": {
            "scale/rotate/jitter/drop_local/drop_global/add_local":
                "ldkong1205/PointCloud-C build/corrupt_utils.py（官方，逐字移植，level=severity-1）",
            "add_gaussian":
                "jiachens/ModelNet40-C data/generate_c.py gaussian_noise 参数表（对应官方 Add-G）",
        },
        "mce": "不在本脚本计算（experiments/eval_shapenetc.py 后续步骤负责）",
    }
    with open(os.path.join(args.out_dir, "index.json"), "w") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    print("已生成 index.json，输出目录: %s" % args.out_dir)


if __name__ == "__main__":
    main()
