# K3 汇总矩阵（三任务 × 三柱）

生成时间: 2026-10-14T00:16:21 | 结果目录: `experiments/results` | Δ 单位 pp；箭头阈值 ±0.5pp；最难档 = 裸基线每轴 acc 最低 level，按升序取前 3 条。

## 表1 三任务增益方向（相对裸基线 Δ，单位 pp）

### ModelNet40 (MN40)（指标: clean acc；任务方向: ↑ +14.03pp，旗舰 vs 基线）

| 臂 | 状态 | clean (Δpp) | dropout=0.875 (Δpp) | gaussian_noise=0.05 (Δpp) | fps=128 (Δpp) |
|---|---|---|---|---|---|
| 裸基线 | ok | 74.91 (基准) | 31.83 (基准) | 41.69 (基准) | 54.54 (基准) |
| σ臂 | ok | 76.94 (+2.03 ↑) | 49.91 (+18.08 ↑) | 51.43 (+9.74 ↑) | 68.69 (+14.15 ↑) |
| DCTAug臂 | ok | 76.76 (+1.85 ↑) | 45.15 (+13.32 ↑) | 51.95 (+10.26 ↑) | 66.15 (+11.61 ↑) |
| 旗舰 | ok | 79.09 (+4.18 ↑) | 51.87 (+20.04 ↑) | 56.05 (+14.36 ↑) | 72.09 (+17.55 ↑) |

> TTA（adaptive_filter_baseline.json，clean+axes，2×（原始 + DCT 低通双前向，logits 平均））：clean 75.38（Δ -0.54pp ↓）

### ScanObjectNN (SONN)（指标: clean acc；任务方向: ↑ +7.97pp，旗舰 vs 基线）

| 臂 | 状态 | clean (Δpp) | rotation_so3=1 (Δpp) | gaussian_noise=0.05 (Δpp) | coarse_quantize=16 (Δpp) |
|---|---|---|---|---|---|
| 裸基线 | ok | 74.25 (基准) | 12.32 (基准) | 18.10 (基准) | 25.05 (基准) |
| σ臂 | ok | 73.70 (-0.56 ↓) | 11.80 (-0.52 ↓) | 18.88 (+0.77 ↑) | 39.38 (+14.33 ↑) |
| DCTAug臂 | ok | 73.11 (-1.15 ↓) | 12.29 (-0.02 →) | 28.85 (+10.74 ↑) | 49.41 (+24.36 ↑) |
| 旗舰 | ok | 72.66 (-1.60 ↓) | 11.45 (-0.87 ↓) | 28.72 (+10.62 ↑) | 48.79 (+23.73 ↑) |

> TTA（sonn_tta_flagship.json，clean_only，2×（原始 + DCT 低通双前向，logits 平均））：clean 72.59（Δ -0.03pp →）

> TTA（sonn_tta_w300.json，clean_only，2×（原始 + DCT 低通双前向，logits 平均））：clean 73.11（Δ +0.00pp →）

### ShapeNetPart (SNP)（指标: instance mIoU；任务方向: → +0.22pp，旗舰 vs 基线）

| 臂 | 状态 | clean (Δpp) | add_local=s5 (Δpp) | drop_local=s5 (Δpp) | drop_global=s5 (Δpp) |
|---|---|---|---|---|---|
| 裸基线 | ok | 82.91 (基准) | 16.67 (基准) | 20.97 (基准) | 22.18 (基准) |
| σ臂 | pending（无排期产物（未定义对应 json）） | — | — | — | — |
| DCTAug臂 | pending（无排期产物（未定义对应 json）） | — | — | — | — |
| 旗舰 | ok | 83.13 (+0.22 →) | — | — | — |

## 表2 零成本账（推理开销 × 增益）

| 任务 | 臂 | 推理开销 | clean 增益(pp) | 最难档增益(pp, 均值) | 状态 |
|---|---|---|---|---|---|
| mn40 | σ臂 | 0（σ 是训练期体素化参数，推理零开销） | +2.03 | +13.99 | ok |
| mn40 | DCTAug臂 | 0（仅训练期频域增强，推理路径不变） | +1.85 | +11.73 | ok |
| mn40 | TTA（adaptive_filter_baseline.json→裸基线） | 2×（原始 + DCT 低通双前向，logits 平均） | -0.54 | +4.35 | ok |
| sonn | σ臂 | 0（σ 是训练期体素化参数，推理零开销） | -0.56 | +4.86 | ok |
| sonn | DCTAug臂 | 0（仅训练期频域增强，推理路径不变） | -1.15 | +11.69 | ok |
| sonn | TTA（sonn_tta_flagship.json→旗舰） | 2×（原始 + DCT 低通双前向，logits 平均） | -0.03 | — | ok |
| sonn | TTA（sonn_tta_w300.json→DCTAug臂） | 2×（原始 + DCT 低通双前向，logits 平均） | +0.00 | — | ok |
| snp | σ臂 | 0（σ 是训练期体素化参数，推理零开销） | — | — | pending |
| snp | DCTAug臂 | 0（仅训练期频域增强，推理路径不变） | — | — | pending |
| snp | TTA | 2×（原始 + DCT 低通双前向，logits 平均） | — | — | pending |

## 表3 三柱覆盖（已有 / 待R链 / 待S链 / 待W链 / pending）

| 柱 | 机制 | MN40 | SONN | SNP | 可替代性 |
|---|---|---|---|---|---|
| 柱2 σ 输入低通剂量 | 高斯场体素化的 σ 旋钮：训练/推理共用的输入低通，免费剂量 | 已有（clean +2.03pp / 最难 +13.99pp） | 已有（clean -0.56pp / 最难 +4.86pp） | pending | 推理期频谱滤波/TTA 可部分替代（柱3），零训练成本 |
| 柱1 DCTAug 频域增强 | 训练期 DCT 频域增强（零推理成本）；旗舰 = DCTAug × σ=0.2 | 已有（clean +1.85pp / 最难 +11.73pp） | 已有（clean -1.15pp / 最难 +11.69pp） | 已有（clean +0.22pp） | 可被学习式频域增强（SFD-ADNet 等）替代，但其训练成本 +89% vs 本文 +1~2% |
| 柱3 频谱 TTA / 门控 | 零重训推理增强：原始 + DCT 低通双 view 平均（2×） | 已有（clean -0.54pp） | 已有（clean -0.03pp） | pending | 与柱1/柱2 正交可叠加；置信度门控可把 2× 降到 ~1.15× |

## 数据锚点与缺失

- ModelNet40 (MN40) 裸基线: e4_final_baseline.json, e5_baseline_s1.json, e5_baseline_s2.json
- ModelNet40 (MN40) σ臂: d3_sigma0.2.json
- ModelNet40 (MN40) DCTAug臂: e5_dctaug_s0.json, e5_dctaug_s1.json, e5_dctaug_s2.json
- ModelNet40 (MN40) 旗舰: e5_dctaug_s02_s0.json, e5_dctaug_s02_s1.json, e5_dctaug_s02_s2.json
- ScanObjectNN (SONN) 裸基线: scanobjectnn_robustness_200.json
- ScanObjectNN (SONN) σ臂: scanobjectnn_robustness_s02.json
- ScanObjectNN (SONN) DCTAug臂: scanobjectnn_robustness_w300.json
- ScanObjectNN (SONN) 旗舰: scanobjectnn_robustness_flagship.json
- ShapeNetPart (SNP) 裸基线: shapenetpart_miou_200.json
  - 鲁棒锚点: shapenetc_mce.json（⚠ ckpt 不一致，ckpt=checkpoints_shapenetpart_100/best_model.pth，mCE=3.859694972839271）
- ShapeNetPart (SNP) 旗舰: shapenetpart_miou_v2.json
- ShapeNetPart (SNP) 未匹配 checkpoint 的 mce 文件: shapenetc_mce.json
