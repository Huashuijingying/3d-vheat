"""K3 汇总矩阵：三任务（MN40 / SONN / SNP）× 三柱（σ / DCTAug / TTA）。

读 experiments/results/ 下各链产出的 json（缺失的跳过并在结果里标 pending），
产出 experiments/results/k3_matrix.json + k3_matrix.md，供论文三张表使用：

  表1 三任务增益方向：每任务 {裸基线, σ臂, DCTAug臂, 旗舰} 的 clean 与最难
      2-3 档数字 + 相对基线 Δ(pp) 与方向箭头；
  表2 零成本账：每臂推理开销（σ=0 / DCTAug=0 / TTA=2×）与对应增益；
  表3 三柱覆盖：机制/增益/可替代性 × MN40/SONN/SNP（已有/待R链/待S链/待W链/pending）。

口径约定：
  - Δ(pp) = (臂值 − 裸基线值) × 100（百分点差）。箭头阈值 DELTA_EPS=0.5pp：↑/↓/→。
  - 「最难档」（数据驱动、跨臂可比）：以裸基线锚点为准，每条轴取 acc 最低的
    level 作为该轴最难档，再按该 acc 升序取前 N_HARDEST 条 (axis, level)；
    同一组 (axis, level) 用于所有臂，臂上缺失记 '—'。
  - 臂文件缺失 → status=pending，不臆造数字；产物在但 schema 不认识 → unparsed。

输入 json 与产链对应（文件名即契约，见 TASKS）：
  SONN  裸基线  scanobjectnn_robustness_200.json（缺则回退 100ep 版）   [R链]
  SONN  σ臂     scanobjectnn_robustness_s02.json                        [R链]
  SONN  DCTAug臂 scanobjectnn_robustness_w300.json                      [W链]
  SONN  旗舰    scanobjectnn_robustness_flagship.json                   [R链]
  SONN  TTA     sonn_tta_*.json（eval_tta_sonn.py: raw/lowpass/tta）     [W链]
  SNP   裸基线  shapenetpart_miou_200.json（缺则回退 100ep 版）          [R链]
  SNP   旗舰    shapenetpart_miou_v2.json                               [S链]
  SNP   鲁棒    shapenetc_mce*.json（按 checkpoint 挂到同 ckpt 的臂）    [已有]
  MN40  裸基线  e4_final_baseline.json + e5_baseline_s{1,2}.json（多seed均值）[已有]
  MN40  σ臂     d3_sigma0.2.json                                        [已有]
  MN40  DCTAug臂 e5_dctaug_s{0,1,2}.json（多seed均值）                   [已有]
  MN40  旗舰    e5_dctaug_s02_s{0,1,2}.json（多seed均值）               [已有]
  MN40  TTA     adaptive_filter_baseline.json（avg@- vs clean@-）       [已有]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------- 常量 ------
DELTA_EPS = 0.5      # pp，方向箭头阈值
N_HARDEST = 3        # 每任务取的最难档数（轴不足时取实际数）
DEFAULT_RESULTS_DIR = "experiments/results"
DEFAULT_OUT_JSON = "experiments/results/k3_matrix.json"
DEFAULT_OUT_MD = "experiments/results/k3_matrix.md"

ARM_LABELS = {"baseline": "裸基线", "sigma": "σ臂",
              "dctaug": "DCTAug臂", "flagship": "旗舰"}
ARM_ORDER = ["baseline", "sigma", "dctaug", "flagship"]
TASK_ORDER = ["mn40", "sonn", "snp"]

TTA_OVERHEAD = {
    "sigma": "0（σ 是训练期体素化参数，推理零开销）",
    "dctaug": "0（仅训练期频域增强，推理路径不变）",
    "tta": "2×（原始 + DCT 低通双前向，logits 平均）",
}

# 臂 -> 候选文件（优先级序）。mode: fallback=取第一个可用；seeds=全部取均值。
TASKS: Dict[str, dict] = {
    "sonn": {
        "label": "ScanObjectNN (SONN)",
        "metric": "clean acc",
        "arms": {
            "baseline": {"files": ["scanobjectnn_robustness_200.json",
                                   "scanobjectnn_robustness.json"],
                         "mode": "fallback", "producer": "R链"},
            "sigma": {"files": ["scanobjectnn_robustness_s02.json"],
                      "mode": "fallback", "producer": "R链"},
            "dctaug": {"files": ["scanobjectnn_robustness_w300.json"],
                       "mode": "fallback", "producer": "W链"},
            "flagship": {"files": ["scanobjectnn_robustness_flagship.json"],
                         "mode": "fallback", "producer": "R链"},
        },
        "tta_glob": "sonn_tta_*.json",
        "tta_reader": "sonn",
        "mce_glob": None,
    },
    "mn40": {
        "label": "ModelNet40 (MN40)",
        "metric": "clean acc",
        "arms": {
            "baseline": {"files": ["e4_final_baseline.json", "e5_baseline_s1.json",
                                   "e5_baseline_s2.json"],
                         "mode": "seeds", "producer": None},
            "sigma": {"files": ["d3_sigma0.2.json"],
                      "mode": "fallback", "producer": None},
            "dctaug": {"files": ["e5_dctaug_s0.json", "e5_dctaug_s1.json",
                                 "e5_dctaug_s2.json"],
                       "mode": "seeds", "producer": None},
            "flagship": {"files": ["e5_dctaug_s02_s0.json", "e5_dctaug_s02_s1.json",
                                   "e5_dctaug_s02_s2.json"],
                         "mode": "seeds", "producer": None},
        },
        "tta_glob": "adaptive_filter_baseline.json",
        "tta_reader": "adaptive",
        "mce_glob": None,
    },
    "snp": {
        "label": "ShapeNetPart (SNP)",
        "metric": "instance mIoU",
        "arms": {
            "baseline": {"files": ["shapenetpart_miou_200.json",
                                   "shapenetpart_miou.json"],
                         "mode": "fallback", "producer": "R链"},
            "sigma": {"files": [], "mode": "fallback", "producer": None},
            "dctaug": {"files": [], "mode": "fallback", "producer": None},
            "flagship": {"files": ["shapenetpart_miou_v2.json"],
                         "mode": "fallback", "producer": "S链"},
        },
        "tta_glob": None,
        "tta_reader": None,
        "mce_glob": "shapenetc_mce*.json",
    },
}

# 表3：三柱（机制描述与可替代性口径来自 ZCODE_HANDOFF.md 决策记录）
PILLARS = [
    {"key": "sigma", "name": "柱2 σ 输入低通剂量",
     "mechanism": "高斯场体素化的 σ 旋钮：训练/推理共用的输入低通，免费剂量",
     "substitutability": "推理期频谱滤波/TTA 可部分替代（柱3），零训练成本"},
    {"key": "dctaug", "name": "柱1 DCTAug 频域增强",
     "mechanism": "训练期 DCT 频域增强（零推理成本）；旗舰 = DCTAug × σ=0.2",
     "substitutability": "可被学习式频域增强（SFD-ADNet 等）替代，但其训练成本 "
                         "+89% vs 本文 +1~2%"},
    {"key": "tta", "name": "柱3 频谱 TTA / 门控",
     "mechanism": "零重训推理增强：原始 + DCT 低通双 view 平均（2×）",
     "substitutability": "与柱1/柱2 正交可叠加；置信度门控可把 2× 降到 ~1.15×"},
]


# ------------------------------------------------------------- 基础工具 ------
def load_json(path: Path):
    """读 json；不存在或损坏返回 None（调用方标 pending/unparsed）。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def delta_pp(arm: Optional[float], base: Optional[float]) -> Optional[float]:
    """百分点差 Δ(pp) = (arm − base) × 100；任一端缺失返回 None。"""
    if arm is None or base is None:
        return None
    return (arm - base) * 100.0


def direction_arrow(delta: Optional[float]) -> str:
    if delta is None:
        return "—"
    if delta > DELTA_EPS:
        return "↑"
    if delta < -DELTA_EPS:
        return "↓"
    return "→"


def _level_key(level: str) -> Tuple:
    """level 排序键：数值型按数值，其余按字符串。"""
    try:
        return (0, float(level), str(level))
    except (TypeError, ValueError):
        return (1, 0.0, str(level))


def select_hardest(axes: Dict[str, Dict[str, float]],
                   k: int = N_HARDEST) -> List[Tuple[str, str]]:
    """最难档：每轴取 acc 最低 level，按该 acc 升序取前 k 条 (axis, level)。"""
    per_axis = []
    for axis, levels in axes.items():
        if not levels:
            continue
        lv, acc = min(levels.items(), key=lambda kv: (kv[1], _level_key(kv[0])))
        per_axis.append((axis, lv, acc))
    per_axis.sort(key=lambda t: (t[2], t[0]))
    return [(axis, lv) for axis, lv, _ in per_axis[:k]]


def _pct(v: Optional[float]) -> str:
    return "—" if v is None else f"{v * 100:.2f}"


def _pp(d: Optional[float]) -> str:
    return "—" if d is None else f"{d:+.2f}"


def _mean(vals: Sequence[float]) -> Optional[float]:
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


# ------------------------------------------------------------- 读入器 ------
def read_robustness(payload) -> Optional[dict]:
    """eval_robustness.py 风格 {axes, clean, meta} → 归一化记录。"""
    if not isinstance(payload, dict):
        return None
    axes_raw, clean = payload.get("axes"), payload.get("clean")
    if not isinstance(axes_raw, dict) or not isinstance(clean, dict):
        return None
    axes: Dict[str, Dict[str, float]] = {}
    for axis, levels in axes_raw.items():
        if not isinstance(levels, dict):
            continue
        recs = {str(lv): float(rec["acc_mean"]) for lv, rec in levels.items()
                if isinstance(rec, dict) and "acc_mean" in rec}
        if recs:
            axes[str(axis)] = recs
    clean_acc = clean.get("acc")
    meta = payload.get("meta") or {}
    return {
        "clean": float(clean_acc) if isinstance(clean_acc, (int, float)) else None,
        "axes": axes,
        "ckpt": meta.get("ckpt"),
        "sigma": meta.get("sigma"),
        "dct_augment": meta.get("dct_augment"),
    }


def read_snp_miou(payload) -> Optional[dict]:
    """eval_shapenetpart.py 风格 {instance_miou, class_miou, checkpoint}。"""
    if not isinstance(payload, dict):
        return None
    v = payload.get("instance_miou")
    if not isinstance(v, (int, float)):
        return None
    return {
        "clean": float(v),
        "axes": {},   # SNP clean 评估无轴；鲁棒档来自 mce json（见 attach_mce）
        "class_miou": payload.get("class_miou"),
        "ckpt": payload.get("checkpoint"),
        "sigma": (payload.get("model_config") or {}).get("sigma"),
        "dct_augment": (payload.get("model_config") or {}).get("dct_augment"),
    }


def read_mce(payload) -> Optional[dict]:
    """eval_shapenetc.py 风格 {clean, miou_raw{损坏:{s1..s5}}, checkpoint}。"""
    if not isinstance(payload, dict):
        return None
    raw = payload.get("miou_raw")
    if not isinstance(raw, dict) or not raw:
        return None
    corrs: Dict[str, Dict[str, float]] = {}
    for corr, sev in raw.items():
        if isinstance(sev, dict):
            recs = {str(s): float(v) for s, v in sev.items()
                    if isinstance(v, (int, float))}
            if recs:
                corrs[str(corr)] = recs
    if not corrs:
        return None
    clean = payload.get("clean") or {}
    c = clean.get("instance_miou")
    return {
        "clean": float(c) if isinstance(c, (int, float)) else None,
        "axes": corrs,           # 统一用 axes 表示 {损坏: {severity: mIoU}}
        "mce": payload.get("mce_approx_vs_pointnetpp"),
        "ckpt": payload.get("checkpoint"),
    }


def read_tta_sonn(payload) -> Optional[dict]:
    """eval_tta_sonn.py 风格 {raw, lowpass, tta, meta}（clean-only TTA）。"""
    if not isinstance(payload, dict):
        return None
    raw, tta = payload.get("raw"), payload.get("tta")
    if not isinstance(raw, dict) or not isinstance(tta, dict):
        return None
    ra, ta = raw.get("acc"), tta.get("acc")
    if not isinstance(ra, (int, float)) or not isinstance(ta, (int, float)):
        return None
    meta = payload.get("meta") or {}
    return {"raw_clean": float(ra), "tta_clean": float(ta), "axes": None,
            "plain_axes": None, "ckpt": meta.get("ckpt"),
            "lowpass": meta.get("lowpass"), "scope": "clean_only"}


def read_tta_adaptive(payload) -> Optional[dict]:
    """eval_adaptive_filter.py 风格 {results: {avg@-, clean@-, ...}}。"""
    if not isinstance(payload, dict):
        return None
    results = payload.get("results")
    if not isinstance(results, dict):
        return None

    def grab(prefix: str) -> Optional[dict]:
        for k, v in results.items():
            if str(k).startswith(prefix) and isinstance(v, dict):
                flat = v.get("axes")
                if isinstance(flat, dict):
                    nested: Dict[str, Dict[str, float]] = {}
                    for key, acc in flat.items():
                        if isinstance(acc, (int, float)) and "/" in str(key):
                            a, lv = str(key).rsplit("/", 1)
                            nested.setdefault(a, {})[lv] = float(acc)
                    c = v.get("clean_acc_mean")
                    return {"clean": float(c) if isinstance(c, (int, float)) else None,
                            "axes": nested}
        return None

    avg, plain = grab("avg"), grab("clean")
    if avg is None or plain is None:
        return None
    meta = payload.get("meta") or {}
    return {"raw_clean": plain["clean"], "tta_clean": avg["clean"],
            "axes": avg["axes"], "plain_axes": plain["axes"],
            "ckpt": meta.get("ckpt"), "lowpass": meta.get("field_lowpass"),
            "scope": "clean+axes"}


TTA_READERS = {"sonn": read_tta_sonn, "adaptive": read_tta_adaptive}


# ------------------------------------------------------------- 臂聚合 ------
def _merge_axes(recs: List[dict]) -> Dict[str, Dict[str, float]]:
    """多 seed 文件的轴合并：同 (axis, level) 取均值。"""
    slot: Dict[str, Dict[str, List[float]]] = {}
    for rec in recs:
        for axis, levels in rec["axes"].items():
            for lv, acc in levels.items():
                slot.setdefault(axis, {}).setdefault(lv, []).append(acc)
    return {a: {lv: sum(v) / len(v) for lv, v in levels.items()}
            for a, levels in slot.items()}


def _aggregate(names: Sequence[str], results_dir: Path, mode: str,
               reader) -> dict:
    """读一批候选文件聚合成臂记录；全部失败 -> status=pending。"""
    used, missing, recs = [], [], []
    for name in names:
        payload = load_json(results_dir / name)
        if payload is None:
            missing.append(name)
            continue
        rec = reader(payload)
        if rec is None:
            missing.append(name)
            continue
        used.append(name)
        recs.append(rec)
    if not recs:
        return {"status": "pending", "files": list(names),
                "files_used": [], "files_missing": list(names),
                "clean": None, "axes": {}, "clean_delta_pp": None,
                "tier_deltas": None, "ckpts": []}
    if mode == "fallback":          # 只用优先级最高的一个
        recs, used = recs[:1], used[:1]
    cleans = [r["clean"] for r in recs if r.get("clean") is not None]
    return {
        "status": "ok",
        "files": list(names),
        "files_used": used,
        "files_missing": missing,
        "fallback_used": mode == "fallback" and len(names) > 1
                         and used[0] != names[0],
        "n_files": len(recs),
        "clean": sum(cleans) / len(cleans) if cleans else None,
        "axes": _merge_axes(recs) if len(recs) > 1 else dict(recs[0]["axes"]),
        "ckpts": [r.get("ckpt") for r in recs],
        "sigma": recs[0].get("sigma"),
        "dct_augment": recs[0].get("dct_augment"),
        "class_miou": recs[0].get("class_miou"),
        "clean_delta_pp": None,   # build_matrix 里回填
        "tier_deltas": None,
    }


# ------------------------------------------------------------- TTA 臂 ------
def _tta_arm_guess(ckpt, filename: str) -> Optional[str]:
    """从 ckpt 路径/文件名猜 TTA 文件对应的臂。"""
    s = f"{ckpt or ''} {filename or ''}"
    if "flagship" in s:
        return "flagship"
    if "s02" in s:
        return "sigma"
    if "w300" in s:
        return "dctaug"
    if "baseline" in s or "_200" in s:
        return "baseline"
    return None


def _collect_tta(spec: dict, results_dir: Path, missing: List[str],
                 unparsed: List[str]) -> List[dict]:
    pattern = spec.get("tta_glob")
    if not pattern:
        return []
    files = sorted(results_dir.glob(pattern))
    if not files:
        missing.append(pattern)
        return []
    reader = TTA_READERS[spec["tta_reader"]]
    entries = []
    for f in files:
        rec = reader(load_json(f))
        if rec is None:
            unparsed.append(f"{f.name}: 不符合 {spec['tta_reader']} TTA schema")
            continue
        gains = None
        if rec.get("axes") and rec.get("plain_axes"):
            gains = {}
            for axis, levels in rec["axes"].items():
                for lv, acc in levels.items():
                    base = rec["plain_axes"].get(axis, {}).get(lv)
                    if base is not None:
                        gains[f"{axis}/{lv}"] = delta_pp(acc, base)
        entries.append({
            "file": f.name,
            "arm": _tta_arm_guess(rec.get("ckpt"), f.name),
            "overhead": TTA_OVERHEAD["tta"],
            "ckpt": rec.get("ckpt"),
            "lowpass": rec.get("lowpass"),
            "scope": rec.get("scope"),
            "raw_clean": rec["raw_clean"],
            "tta_clean": rec["tta_clean"],
            "clean_delta_pp": delta_pp(rec["tta_clean"], rec["raw_clean"]),
            "tier_gains": gains,
        })
    return entries


# --------------------------------------------------------- SNP mce 挂载 ------
def _attach_mce(task: dict, spec: dict, results_dir: Path,
                missing: List[str], unparsed: List[str]) -> None:
    """把 shapenetc_mce*.json 按 checkpoint 挂到同 ckpt 的臂上（SNP 鲁棒档）。"""
    pattern = spec.get("mce_glob")
    if not pattern:
        return
    files = sorted(results_dir.glob(pattern))
    if not files:
        missing.append(pattern)
        return
    by_ckpt = {}
    for arm, rec in task["arms"].items():
        if rec.get("status") == "ok" and rec.get("ckpts"):
            for c in rec["ckpts"]:
                if c:
                    by_ckpt[c] = arm
    unmatched = []
    for f in files:
        rec = read_mce(load_json(f))
        if rec is None:
            unparsed.append(f"{f.name}: 不符合 shapenetc_mce schema")
            continue
        arm = by_ckpt.get(rec.get("ckpt"))
        if arm is None:
            unmatched.append(f.name)
            arm = "baseline"   # 兜底挂到裸基线，数字仍展示但标注 ckpt 不一致
        target = task["arms"][arm]
        if target.get("status") != "ok":
            target = task["arms"]["baseline"]
            if target.get("status") != "ok":
                unmatched.append(f.name)
                continue
        merged = dict(target.get("axes") or {})
        for corr, sev in rec["axes"].items():
            merged.setdefault(corr, {}).update(sev)
        target["axes"] = merged
        target["mce_anchor"] = {"file": f.name, "ckpt": rec.get("ckpt"),
                                "mce": rec.get("mce"), "clean": rec.get("clean"),
                                "ckpt_matched": arm != "baseline"
                                                or by_ckpt.get(rec.get("ckpt")) == "baseline"}
    if unmatched:
        task["mce_unmatched"] = unmatched


# ------------------------------------------------------------- 主构建 ------
def build_matrix(results_dir) -> dict:
    rd = Path(results_dir)
    matrix: dict = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "results_dir": str(rd),
        "delta_eps_pp": DELTA_EPS,
        "n_hardest": N_HARDEST,
        "tasks": {},
        "table2": [],
        "table3": [],
        "missing": [],
        "unparsed": [],
    }
    for tkey in TASK_ORDER:
        spec = TASKS[tkey]
        reader = read_snp_miou if tkey == "snp" else read_robustness
        task = {"label": spec["label"], "metric": spec["metric"], "arms": {}}

        for arm in ARM_ORDER:
            asp = spec["arms"][arm]
            if not asp["files"]:
                task["arms"][arm] = {
                    "status": "pending", "reason": "无排期产物（未定义对应 json）",
                    "files": [], "files_used": [], "files_missing": [],
                    "clean": None, "axes": {}, "clean_delta_pp": None,
                    "tier_deltas": None,
                }
                continue
            rec = _aggregate(asp["files"], rd, asp["mode"], reader)
            rec["producer"] = asp["producer"]
            task["arms"][arm] = rec
            if rec["status"] != "ok":
                matrix["missing"].extend(asp["files"])

        # SNP：把 mce 鲁棒档挂到臂上（其余任务鲁棒档已随 robustness json 读入）
        if spec.get("mce_glob"):
            _attach_mce(task, spec, rd, matrix["missing"], matrix["unparsed"])

        # 最难档以裸基线锚点选定，全臂共用
        base = task["arms"]["baseline"]
        tiers = select_hardest(base.get("axes") or {}) if base["status"] == "ok" else []
        task["hardest_tiers"] = tiers if (tiers and base.get("axes")) else []

        for arm in ARM_ORDER:                      # 回填 Δ
            rec = task["arms"][arm]
            if rec["status"] != "ok":
                continue
            rec["clean_delta_pp"] = delta_pp(rec.get("clean"), base.get("clean")) \
                if arm != "baseline" else (0.0 if rec.get("clean") is not None else None)
            if tiers:
                vals = [(rec.get("axes") or {}).get(a, {}).get(lv) for a, lv in tiers]
                if all(v is None for v in vals):
                    # 臂上没有任何鲁棒档数据（如 SNP 旗舰无对应 mce）→ 不给 Δ
                    rec["tier_values"] = None
                    rec["tier_deltas"] = None
                else:
                    rec["tier_values"] = vals
                    rec["tier_deltas"] = \
                        [delta_pp(v, bv) for v, bv in
                         zip(vals, base.get("tier_values") or vals)] \
                        if arm != "baseline" else [0.0] * len(tiers)
            else:
                rec["tier_values"] = None
                rec["tier_deltas"] = None

        # 任务方向 = 旗舰 vs 基线（clean + 最难档均值）；旗舰缺则 pending
        flag = task["arms"]["flagship"]
        if flag["status"] == "ok":
            ds = [flag.get("clean_delta_pp")] + list(flag.get("tier_deltas") or [])
            mean_d = _mean(ds)
            task["direction"] = {"arm": "flagship", "mean_delta_pp": mean_d,
                                 "arrow": direction_arrow(mean_d)}
        else:
            task["direction"] = {"arm": None, "mean_delta_pp": None,
                                 "arrow": "—"}

        task["tta"] = _collect_tta(spec, rd, matrix["missing"], matrix["unparsed"])
        matrix["tasks"][tkey] = task

    matrix["table2"] = _build_table2(matrix)
    matrix["table3"] = _build_table3(matrix)
    matrix["missing"] = sorted(set(matrix["missing"]))
    return matrix


# ------------------------------------------------------------- 表2 / 表3 ------
def _build_table2(matrix: dict) -> List[dict]:
    """零成本账：每臂推理开销（σ=0 / DCTAug=0 / TTA=2×）与对应增益。"""
    rows = []
    for tkey in TASK_ORDER:
        task = matrix["tasks"][tkey]
        for arm in ("sigma", "dctaug"):
            rec = task["arms"][arm]
            rows.append({
                "task": tkey, "arm": arm, "label": ARM_LABELS[arm],
                "overhead": TTA_OVERHEAD[arm],
                "clean_gain_pp": rec.get("clean_delta_pp"),
                "hardest_gain_pp": _mean(rec.get("tier_deltas") or []),
                "status": rec["status"],
                "producer": rec.get("producer"),
            })
        entries = task["tta"]
        if entries:
            for e in entries:
                rows.append({
                    "task": tkey, "arm": "tta",
                    "label": f"TTA（{e['file']}{'→' + ARM_LABELS[e['arm']] if e['arm'] else ''}）",
                    "overhead": TTA_OVERHEAD["tta"],
                    "clean_gain_pp": e["clean_delta_pp"],
                    "hardest_gain_pp": _mean(list((e.get("tier_gains") or {}).values())),
                    "status": "ok",
                    "producer": "W链" if tkey == "sonn" else None,
                })
        else:
            rows.append({
                "task": tkey, "arm": "tta", "label": "TTA",
                "overhead": TTA_OVERHEAD["tta"],
                "clean_gain_pp": None, "hardest_gain_pp": None,
                "status": "pending",
                "producer": TASKS[tkey].get("tta_glob") and ("W链" if tkey == "sonn" else None),
            })
    return rows


def _coverage_status(matrix: dict, pillar: str, tkey: str) -> str:
    """表3 状态：已有 / 待R链 / 待S链 / 待W链 / pending。"""
    task = matrix["tasks"][tkey]
    if pillar == "tta":
        if task["tta"]:
            return "已有"
        if tkey == "snp" or TASKS[tkey].get("tta_glob") is None:
            return "pending"       # 分割 TTA 无排期产物
        return "待W链" if tkey == "sonn" else "pending"
    if pillar == "dctaug":
        # DCTAug 柱证据 = DCTAug 臂或旗舰（DCTAug×σ）
        sources = [task["arms"]["dctaug"], task["arms"]["flagship"]]
        primary = sources[0] if sources[0].get("files") else sources[1]
    else:
        sources = [task["arms"]["sigma"]]
        primary = sources[0]
    if any(s.get("status") == "ok" for s in sources):
        return "已有"
    producer = primary.get("producer")
    return f"待{producer}" if producer else "pending"


def _pillar_gain_text(matrix: dict, pillar: str, tkey: str) -> Optional[str]:
    task = matrix["tasks"][tkey]
    if pillar == "tta":
        entries = task["tta"]
        if not entries:
            return None
        e = entries[0]
        return f"clean {_pp(e['clean_delta_pp'])}pp"
    if pillar == "dctaug":
        rec = (task["arms"]["dctaug"] if task["arms"]["dctaug"].get("status") == "ok"
               else task["arms"]["flagship"])
    else:
        rec = task["arms"]["sigma"]
    if rec.get("status") != "ok":
        return None
    hardest = _mean(rec.get("tier_deltas") or [])
    return f"clean {_pp(rec.get('clean_delta_pp'))}pp" + \
           (f" / 最难 {_pp(hardest)}pp" if hardest is not None else "")


def _build_table3(matrix: dict) -> List[dict]:
    rows = []
    for pillar in PILLARS:
        for tkey in TASK_ORDER:
            status = _coverage_status(matrix, pillar["key"], tkey)
            gain = _pillar_gain_text(matrix, pillar["key"], tkey) \
                if status == "已有" else None
            rows.append({
                "pillar": pillar["key"], "pillar_name": pillar["name"],
                "task": tkey, "status": status,
                "gain": gain, "mechanism": pillar["mechanism"],
                "substitutability": pillar["substitutability"],
            })
    return rows


# ------------------------------------------------------------- 渲染 ------
def render_md(m: dict) -> str:
    lines: List[str] = []
    ap = lines.append
    ap("# K3 汇总矩阵（三任务 × 三柱）")
    ap("")
    ap(f"生成时间: {m['generated_at']} | 结果目录: `{m['results_dir']}` | "
       f"Δ 单位 pp；箭头阈值 ±{m['delta_eps_pp']}pp；"
       f"最难档 = 裸基线每轴 acc 最低 level，按升序取前 {m['n_hardest']} 条。")
    ap("")

    # ---- 表1 ----
    ap("## 表1 三任务增益方向（相对裸基线 Δ，单位 pp）")
    for tkey in TASK_ORDER:
        task = m["tasks"][tkey]
        ap("")
        d = task["direction"]
        ap(f"### {task['label']}（指标: {task['metric']}；"
           f"任务方向: {d['arrow']} "
           f"{_pp(d['mean_delta_pp'])}pp，旗舰 vs 基线）")
        ap("")
        tiers = task["hardest_tiers"]
        header = ["臂", "状态", "clean (Δpp)"] + \
                 [f"{a}={lv} (Δpp)" for a, lv in tiers]
        ap("| " + " | ".join(header) + " |")
        ap("|" + "---|" * len(header))
        for arm in ARM_ORDER:
            rec = task["arms"][arm]
            label = ARM_LABELS[arm]
            if rec["status"] != "ok":
                reason = rec.get("reason") or (
                    f"待{rec['producer']}" if rec.get("producer") else "文件缺失")
                ap(f"| {label} | pending（{reason}） | — | " +
                   " | ".join(["—"] * len(tiers)) + " |")
                continue
            cd = rec.get("clean_delta_pp")
            clean_cell = _pct(rec.get("clean")) + \
                (" (基准)" if arm == "baseline" else f" ({_pp(cd)} {direction_arrow(cd)})")
            cells = [label, "ok", clean_cell]
            for i, (a, lv) in enumerate(tiers):
                acc = (rec.get("tier_values") or [None] * len(tiers))[i]
                td = (rec.get("tier_deltas") or [None] * len(tiers))[i]
                if acc is None:
                    cells.append("—")
                elif arm == "baseline":
                    cells.append(f"{_pct(acc)} (基准)")
                else:
                    cells.append(f"{_pct(acc)} ({_pp(td)} {direction_arrow(td)})")
            ap("| " + " | ".join(cells) + " |")
        if not tiers:
            ap("")
            ap("> 最难档 pending：裸基线鲁棒锚点缺失。")
        for e in task["tta"]:
            ap("")
            ap(f"> TTA（{e['file']}，{e['scope']}，{e['overhead']}）："
               f"clean {_pct(e['tta_clean'])}（Δ {_pp(e['clean_delta_pp'])}pp "
               f"{direction_arrow(e['clean_delta_pp'])}）")
    ap("")

    # ---- 表2 ----
    ap("## 表2 零成本账（推理开销 × 增益）")
    ap("")
    ap("| 任务 | 臂 | 推理开销 | clean 增益(pp) | 最难档增益(pp, 均值) | 状态 |")
    ap("|---|---|---|---|---|---|")
    for r in m["table2"]:
        ap(f"| {r['task']} | {r['label']} | {r['overhead']} | "
           f"{_pp(r['clean_gain_pp'])} | {_pp(r['hardest_gain_pp'])} | "
           f"{r['status']} |")
    ap("")

    # ---- 表3 ----
    ap("## 表3 三柱覆盖（已有 / 待R链 / 待S链 / 待W链 / pending）")
    ap("")
    ap("| 柱 | 机制 | MN40 | SONN | SNP | 可替代性 |")
    ap("|---|---|---|---|---|---|")
    for pillar in PILLARS:
        cells = []
        for tkey in TASK_ORDER:
            row = next(r for r in m["table3"]
                       if r["pillar"] == pillar["key"] and r["task"] == tkey)
            cell = row["status"] + (f"（{row['gain']}）" if row["gain"] else "")
            cells.append(cell)
        ap(f"| {pillar['name']} | {pillar['mechanism']} | "
           + " | ".join(cells) + f" | {pillar['substitutability']} |")
    ap("")

    # ---- 数据锚点与缺失 ----
    ap("## 数据锚点与缺失")
    ap("")
    for tkey in TASK_ORDER:
        task = m["tasks"][tkey]
        for arm in ARM_ORDER:
            rec = task["arms"][arm]
            if rec.get("status") == "ok":
                note = "（回退文件）" if rec.get("fallback_used") else ""
                ap(f"- {task['label']} {ARM_LABELS[arm]}: "
                   f"{', '.join(rec['files_used'])}{note}")
                if rec.get("mce_anchor"):
                    an = rec["mce_anchor"]
                    tag = "" if an.get("ckpt_matched") else "⚠ ckpt 不一致，"
                    ap(f"  - 鲁棒锚点: {an['file']}（{tag}ckpt={an['ckpt']}，"
                       f"mCE={an.get('mce')}）")
        if task.get("mce_unmatched"):
            ap(f"- {task['label']} 未匹配 checkpoint 的 mce 文件: "
               f"{', '.join(task['mce_unmatched'])}")
    if m["missing"]:
        ap(f"- 缺失（pending）: {', '.join(m['missing'])}")
    if m["unparsed"]:
        ap(f"- 无法解析: {'; '.join(m['unparsed'])}")
    return "\n".join(lines)


# ------------------------------------------------------------- 入口 ------
def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    p.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    p.add_argument("--out-md", default=DEFAULT_OUT_MD)
    args = p.parse_args(argv)

    m = build_matrix(args.results_dir)
    out_json, out_md = Path(args.out_json), Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(m, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    out_md.write_text(render_md(m) + "\n", encoding="utf-8")

    n_ok = sum(1 for t in m["tasks"].values()
               for a in t["arms"].values() if a.get("status") == "ok")
    n_all = sum(len(t["arms"]) for t in m["tasks"].values())
    print(f"[OK] {out_json} | {out_md} | 臂 {n_ok}/{n_all} ok, "
          f"缺失 {len(m['missing'])}, 未解析 {len(m['unparsed'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
