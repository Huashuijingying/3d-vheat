"""k3_matrix 汇总器测试：假 json 验证 Δ 计算、最难档选取与 pending 逻辑。"""
import json

import pytest

from experiments.report import k3_matrix as km


# ---------------------------------------------------------------- 工具 ------
def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def robustness(clean_acc, axes, ckpt="checkpoints_x/best_model.pth"):
    """eval_robustness.py 风格的假 payload。axes: {axis: {level: acc}}"""
    return {
        "clean": {"acc": clean_acc, "n": 100},
        "axes": {
            a: {lv: {"acc_mean": v, "acc_std": 0.0, "per_seed": [v]}
                for lv, v in levels.items()}
            for a, levels in axes.items()
        },
        "meta": {"ckpt": ckpt, "sigma": 0.05, "dct_augment": False},
    }


# ------------------------------------------------------- Δ 与方向箭头 ------
def test_delta_pp_and_arrow():
    assert km.delta_pp(0.72, 0.70) == pytest.approx(2.0)
    assert km.delta_pp(0.68, 0.70) == pytest.approx(-2.0)
    assert km.delta_pp(None, 0.70) is None
    assert km.direction_arrow(2.0) == "↑"
    assert km.direction_arrow(-2.0) == "↓"
    assert km.direction_arrow(0.1) == "→"   # 阈值内记平
    assert km.direction_arrow(None) == "—"


def test_delta_pp_uses_percentage_points():
    # 0.70 -> 0.75 = +5.00 pp（百分位差，不是相对百分比）
    assert km.delta_pp(0.75, 0.70) == pytest.approx(5.0)


# ------------------------------------------------------- 最难档选取 ------
def test_select_hardest_picks_lowest_acc_level_per_axis():
    axes = {
        "gaussian_noise": {"0.01": 0.90, "0.05": 0.50},
        "dropout": {"0.25": 0.80, "0.875": 0.20},
        "coarse_quantize": {"16": 0.30, "32": 0.70},
    }
    tiers = km.select_hardest(axes, k=3)
    # 按“该轴最难档 acc”升序：dropout(0.20) < coarse(0.30) < noise(0.50)
    assert tiers == [("dropout", "0.875"), ("coarse_quantize", "16"),
                     ("gaussian_noise", "0.05")]
    assert km.select_hardest(axes, k=2) == tiers[:2]


def test_select_hardest_handles_empty():
    assert km.select_hardest({}, k=3) == []


# ------------------------------------------------------- pending 逻辑 ------
def test_missing_arms_marked_pending(tmp_path):
    # 只放 SONN 裸基线，其余全缺
    write_json(tmp_path / "scanobjectnn_robustness.json",
               robustness(0.70, {"dropout": {"0.5": 0.60, "0.875": 0.30}}))
    m = km.build_matrix(tmp_path)

    sonn = m["tasks"]["sonn"]["arms"]
    assert sonn["baseline"]["status"] == "ok"
    assert sonn["baseline"]["files_missing"] == ["scanobjectnn_robustness_200.json"]
    assert sonn["sigma"]["status"] == "pending"
    assert sonn["dctaug"]["status"] == "pending"
    assert sonn["flagship"]["status"] == "pending"

    # 整任务缺失 -> 任务级 pending，不抛异常
    for tkey in ("mn40", "snp"):
        assert all(a["status"] == "pending" for a in m["tasks"][tkey]["arms"].values())

    # 表3 状态词
    cov = {(r["pillar"], r["task"]): r["status"] for r in m["table3"]}
    assert cov[("sigma", "sonn")] == "待R链"
    assert cov[("tta", "sonn")] == "待W链"
    assert cov[("sigma", "snp")] == "pending"
    assert cov[("dctaug", "snp")] == "待S链"
    assert cov[("sigma", "mn40")] == "pending"  # MN40 假目录里没有 d3_sigma0.2

    # 缺失清单要记录候选文件名
    assert "scanobjectnn_robustness_s02.json" in m["missing"]


def test_pending_arm_yields_em_dash_rows_in_md(tmp_path):
    write_json(tmp_path / "scanobjectnn_robustness.json",
               robustness(0.70, {"dropout": {"0.875": 0.30}}))
    m = km.build_matrix(tmp_path)
    md = km.render_md(m)
    assert "pending" in md and "待R链" in md
    assert "—" in md


# ------------------------------------------------------- Δ 端到端 ------
def test_delta_computation_end_to_end(tmp_path):
    base_axes = {"dropout": {"0.25": 0.60, "0.875": 0.30},
                 "gaussian_noise": {"0.01": 0.70, "0.05": 0.40}}
    write_json(tmp_path / "scanobjectnn_robustness_200.json",
               robustness(0.70, base_axes, ckpt="ckpt_base"))
    # σ臂：clean +0.02，每档 +0.01
    sigma_axes = {"dropout": {"0.25": 0.61, "0.875": 0.31},
                  "gaussian_noise": {"0.01": 0.71, "0.05": 0.41}}
    write_json(tmp_path / "scanobjectnn_robustness_s02.json",
               robustness(0.72, sigma_axes, ckpt="ckpt_sigma"))
    # w300 缺 -> DCTAug臂 pending；旗舰 clean +0.04
    write_json(tmp_path / "scanobjectnn_robustness_flagship.json",
               robustness(0.74, {"dropout": {"0.25": 0.63, "0.875": 0.33},
                                 "gaussian_noise": {"0.01": 0.73, "0.05": 0.43}},
                          ckpt="ckpt_flag"))

    m = km.build_matrix(tmp_path)
    sonn = m["tasks"]["sonn"]
    assert sonn["arms"]["baseline"]["clean"] == pytest.approx(0.70)
    assert sonn["arms"]["sigma"]["clean_delta_pp"] == pytest.approx(2.0)
    assert sonn["arms"]["flagship"]["clean_delta_pp"] == pytest.approx(4.0)
    assert sonn["arms"]["dctaug"]["status"] == "pending"

    # 最难档（按轴取各自最低档，轴数只有 2 → 取 2 档）：
    # dropout0.875(0.30) < noise0.05(0.40)
    assert sonn["hardest_tiers"] == [("dropout", "0.875"),
                                     ("gaussian_noise", "0.05")]
    assert sonn["arms"]["sigma"]["tier_deltas"][0] == pytest.approx(1.0)
    assert sonn["arms"]["flagship"]["tier_deltas"][1] == pytest.approx(3.0)

    md = km.render_md(m)
    assert "+2.00" in md and "+4.00" in md


# ------------------------------------------------------- 多 seed 聚合 ------
def test_multi_seed_mean_for_mn40_baseline(tmp_path):
    write_json(tmp_path / "e4_final_baseline.json",
               robustness(0.74, {"gaussian_noise": {"0.005": 0.75, "0.05": 0.45}},
                          ckpt="ckpt_s0"))
    write_json(tmp_path / "e5_baseline_s1.json",
               robustness(0.76, {"gaussian_noise": {"0.005": 0.77, "0.05": 0.47}},
                          ckpt="ckpt_s1"))
    # e5_baseline_s2.json 缺失 -> 记入 files_missing，均值只用两个 seed
    write_json(tmp_path / "e5_dctaug_s0.json",
               robustness(0.77, {"gaussian_noise": {"0.005": 0.78, "0.05": 0.50}},
                          ckpt="ckpt_dct"))
    m = km.build_matrix(tmp_path)
    mn40 = m["tasks"]["mn40"]
    base = mn40["arms"]["baseline"]
    assert base["status"] == "ok"
    assert base["clean"] == pytest.approx((0.74 + 0.76) / 2)
    assert base["axes"]["gaussian_noise"]["0.05"] == pytest.approx(0.46)
    assert "e5_baseline_s2.json" in base["files_missing"]
    assert mn40["arms"]["dctaug"]["clean_delta_pp"] == pytest.approx(2.0)


# ------------------------------------------------------- TTA 读入 ------
def test_sonn_tta_schema(tmp_path):
    write_json(tmp_path / "scanobjectnn_robustness_200.json",
               robustness(0.70, {"dropout": {"0.875": 0.30}}, ckpt="ckpt_base"))
    write_json(tmp_path / "sonn_tta_baseline.json", {
        "meta": {"ckpt": "checkpoints_sonn_pb_t50_rs_200/best_model.pth",
                 "lowpass": 0.5, "fp32": True},
        "raw": {"acc": 0.70, "n": 100},
        "lowpass": {"acc": 0.71, "n": 100, "cutoff": 0.5},
        "tta": {"acc": 0.73, "n": 100},
    })
    m = km.build_matrix(tmp_path)
    tta = m["tasks"]["sonn"]["tta"]
    assert len(tta) == 1
    assert tta[0]["arm"] == "baseline"
    assert tta[0]["clean_delta_pp"] == pytest.approx(3.0)
    assert tta[0]["overhead"].startswith("2×")
    rows = [r for r in m["table2"] if r["task"] == "sonn" and r["arm"] == "tta"]
    assert rows and rows[0]["status"] == "ok"
    cov = {(r["pillar"], r["task"]): r["status"] for r in m["table3"]}
    assert cov[("tta", "sonn")] == "已有"


def test_mn40_adaptive_filter_tta_schema(tmp_path):
    write_json(tmp_path / "e4_final_baseline.json",
               robustness(0.74, {"gaussian_noise": {"0.05": 0.45}}, ckpt="c"))
    write_json(tmp_path / "adaptive_filter_baseline.json", {
        "meta": {"ckpt": "checkpoints_heatab_pilot_baseline_g16_tiny/best_model.pth"},
        "results": {
            "clean@-": {"axes": {"gaussian_noise/0.05": 0.40}, "clean_acc_mean": 0.76},
            "avg@-": {"axes": {"gaussian_noise/0.05": 0.55}, "clean_acc_mean": 0.7536},
        },
    })
    m = km.build_matrix(tmp_path)
    tta = m["tasks"]["mn40"]["tta"]
    assert len(tta) == 1 and tta[0]["arm"] == "baseline"
    assert tta[0]["clean_delta_pp"] == pytest.approx((0.7536 - 0.76) * 100)
    # 最难档（gaussian_noise/0.05）TTA 增益 = 0.55 - 0.40 = +15pp
    assert tta[0]["tier_gains"]["gaussian_noise/0.05"] == pytest.approx(15.0)


def test_unparsable_tta_file_is_reported_not_crash(tmp_path):
    write_json(tmp_path / "scanobjectnn_robustness.json",
               robustness(0.70, {"dropout": {"0.875": 0.30}}))
    write_json(tmp_path / "sonn_tta_weird.json", {"hello": "world"})
    m = km.build_matrix(tmp_path)
    assert m["tasks"]["sonn"]["tta"] == []
    assert any("sonn_tta_weird.json" in s for s in m["unparsed"])


# ------------------------------------------------------- SNP + mCE ------
def test_snp_miou_with_mce_anchor(tmp_path):
    write_json(tmp_path / "shapenetpart_miou.json", {
        "checkpoint": "checkpoints_shapenetpart_100/best_model.pth",
        "instance_miou": 0.713, "class_miou": 0.565,
    })
    write_json(tmp_path / "shapenetc_mce.json", {
        "checkpoint": "checkpoints_shapenetpart_100/best_model.pth",
        "clean": {"instance_miou": 0.713},
        "miou_raw": {"add_gaussian": {"s4": 0.55, "s5": 0.50},
                     "drop_global": {"s4": 0.60, "s5": 0.45}},
        "mce_approx_vs_pointnetpp": 3.86,
    })
    m = km.build_matrix(tmp_path)
    snp = m["tasks"]["snp"]
    base = snp["arms"]["baseline"]
    assert base["status"] == "ok"
    assert base["clean"] == pytest.approx(0.713)
    # 最难档按 s5 升序：drop_global(0.45) < add_gaussian(0.50)
    assert snp["hardest_tiers"] == [("drop_global", "s5"), ("add_gaussian", "s5")]
    assert base["tier_deltas"] == [pytest.approx(0.0), pytest.approx(0.0)]
    cov = {(r["pillar"], r["task"]): r["status"] for r in m["table3"]}
    assert cov[("dctaug", "snp")] == "待S链"  # v2 缺
    assert cov[("tta", "snp")] == "pending"   # 分割 TTA 无排期


def test_snp_v2_flagship_delta(tmp_path):
    write_json(tmp_path / "shapenetpart_miou.json", {
        "checkpoint": "checkpoints_shapenetpart_100/best_model.pth",
        "instance_miou": 0.713, "class_miou": 0.565,
    })
    write_json(tmp_path / "shapenetc_mce.json", {
        "checkpoint": "checkpoints_shapenetpart_100/best_model.pth",
        "clean": {"instance_miou": 0.713},
        "miou_raw": {"add_gaussian": {"s5": 0.50}},
    })
    write_json(tmp_path / "shapenetpart_miou_v2.json", {
        "checkpoint": "checkpoints_shapenetpart_v2/best_model.pth",
        "instance_miou": 0.743, "class_miou": 0.600,
    })
    m = km.build_matrix(tmp_path)
    snp = m["tasks"]["snp"]
    assert snp["arms"]["flagship"]["status"] == "ok"
    assert snp["arms"]["flagship"]["clean_delta_pp"] == pytest.approx(3.0)
    # v2 没有对应 mce -> 最难档为空
    assert snp["arms"]["flagship"]["tier_deltas"] is None


# ------------------------------------------------------- 产物落盘 ------
def test_main_writes_json_and_md(tmp_path):
    write_json(tmp_path / "scanobjectnn_robustness.json",
               robustness(0.70, {"dropout": {"0.875": 0.30}}))
    out_json = tmp_path / "k3_matrix.json"
    out_md = tmp_path / "k3_matrix.md"
    rc = km.main(["--results-dir", str(tmp_path),
                  "--out-json", str(out_json), "--out-md", str(out_md)])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "tasks" in payload and "table3" in payload
    text = out_md.read_text(encoding="utf-8")
    assert "表1" in text and "表2" in text and "表3" in text
