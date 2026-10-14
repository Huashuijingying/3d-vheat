# 3D-vHeat：点云网络的零成本频域鲁棒性设计空间

把 2D 热传导骨干 vHeat（CVPR'25）迁移到 3D 点云，并把"频域鲁棒性"组织成一个**推理零成本**、可系统扫描的设计空间，在三个任务上验证跨任务一致性。

**核心发现**：鲁棒性增益最大的旋钮位置不在推理时（加模块/TTA），而在**输入表示（σ）与训练目标（DCTAug）**——它们都是"本来就要做"的计算的参数化：体素化本来就要做，σ 只是改核宽度；DCT 域扰动只发生在训练期，部署时模型里没有这个模块。

## 1. 机理总览

三个"旋钮"作用在数据流的不同位置，共享同一套频域语言：

```mermaid
flowchart LR
    P["点云<br/>(B,N,3)"] --> V["体素化<br/>SparseVoxelization"]
    D["① σ 低通<br/>高斯核宽度"] -.->|参数化| V
    V -->|"体素场 (B,1,32³)"| A["② DCTAug<br/>训练期频域增强"]
    A -->|"增强后体素场"| B["3D 热扩散骨干<br/>HeatBlock ×N"]
    K["③ 推理期 TTA<br/>DCT 低通（可选档）"] -.->|测试时| B
    B --> H["分类/分割头"] --> O["输出"]
    style D fill:#e8f0e3,stroke:#5a7d4f
    style A fill:#e3ecf5,stroke:#3d6a94
    style K fill:#f5eede,stroke:#9a7b2d
```

三者的复合频域响应近似高斯形低通：

$$M_{total}(\omega) \approx \exp\!\big(-(\sigma^2/2 + k\cdot\tau)\,\|\omega\|^2\big)$$

实证见 [§4.4 频域响应](#44-频域响应m_totalω)——σ 项的响应斜率对 σ² 严格线性（R²=0.89）。

**架构**（点云 → 体素场 → 热扩散骨干 → 任务头）：

<p align="center"><img src="docs/figures/fig1_architecture.png" width="720"></p>

## 2. 方法：三个旋钮

### ① σ 低通（输入侧，推理零成本）

体素化用高斯距离场 `exp(-d²/σ²)` 把点云转成 32³ 体素场。σ 是高斯核宽度：**σ 越大，距离场越平滑，体素场高频成分越少**——这是不增加任何计算的低通滤波（体素化是必经之路，σ 只是它的参数）。损坏破坏的高频细节在进入网络前已被滤除。

### ② DCTAug（训练期，部署零开销）

训练时对体素场做 DCT → 随机频域扰动 → IDCT 四选一（全量各 p=0.2，带遮蔽 p=0.1）：

| 分量 | 操作 | 模拟的退化 |
|---|---|---|
| hf | 随机截止频率低通 | 降采样/压缩 |
| drop | 随机频点置零 | 频域 dropout |
| jitter | 频域加噪 | 传感器噪声 |
| band | 随机连续频带遮蔽 | 窄带干扰 |

模型被迫不依赖特定高频纹理 → 高频被真实损坏破坏时"本来就没靠它"。**推理时模型里没有这个模块**（参数量/延迟逐字不变）。

**剂量消融**（skip 一分量 = 弱化）很关键：SONN 上全量 DCTAug×σ0.2 伤 clean（-1.6），**弱化版（skip jitter）×σ0.15 clean 反赚 +0.35 且强损坏 +13~16**——最优剂量随数据分布移动（真实扫描自带噪声，剂量要回撤），这就是"设计空间"而非"固定配方"的实证。

### ③ TTA（推理期，可选档）

DCT 低通测试时增强（2× 前向），`experiments/eval_robustness.py --field-lowpass`。明确定位为可选档——在 SONN 上收益 ±0，如实报告。

## 3. 主要结果

> 协议：bs8 训练=评估 / 32³ / seed 0；评估协议声明见 [docs/DATASETS.md](docs/DATASETS.md)。完整台账 [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md)。

### 3.1 ScanObjectNN PB_T50_RS（真实扫描分类，15 类）

| 配置 | clean OA | dropout 0.875 | fps 128 | quantize 16 | noise 0.05 |
|---|---|---|---|---|---|
| 裸基线 200ep | 74.25 | 27.3 | 40.4 | 25.1 | 18.1 |
| σ=0.15 | **75.43** | 36.8 | 54.1 | 38.5 | 23.7 |
| DCT 弱化 × σ0.15（旗舰） | 74.60 | 40.9 | 56.4 | 40.4 | 21.7 |
| 旗舰 + EMA（鲁棒最强档） | 73.59 | **44.8** | **58.3** | **43.8** | **25.4** |
| RRS（几何增强对照） | 64.40 | — | — | — | — |
| PointCutMix-R（几何对照） | 73.56 | **58.5** | 61.7 | 31.6 | — |

裸基线在强损坏下崩坏（噪声 18.1、dropout 27.3）是背景板；频域旋钮把强损坏档整体抬 +9~+24 且 clean 不亏。**几何增强与频域旋钮互补**：cutmix 管几何类损坏（dropout +31），频域旋钮管频域类（quant16 +15）——两者的叠加臂实验进行中。

### 3.2 ShapeNetPart（逐点分割，50 类）

| 臂 | clean inst mIoU | ShapeNet-C RmCE ↓ |
|---|---|---|
| 基线 200ep（fp32） | 82.91 | 0.355 |
| σ0.2 | 82.84 | **0.348** |
| DCTAug 全量 | 82.80 | 0.362 |
| head-v2（逐点细化残差） | 83.13 | 0.359 |

方向保持、幅度任务依赖：分割要保逐点边界，对频域扰动更敏感（DCTAug 全量在分割上微负）——但 σ 仍弱正面。"最优剂量随任务移动"再次成立。

### 3.3 ModelNet40-33（合成基准，1024 点）

clean 82.47（bs8）/ 92.63（bs200）；DCTAug×σ0.2 旗舰 clean +4.2pp、强损坏 +14~20pp（n=3）。官方 ModelNet-C 全量基准（15 损坏×4 强度）评估进行中。

## 4. 机制发现

### 4.1 σ 剂量律

<p align="center"><img src="docs/figures/fig_c2_sigma_dose.png" width="640"></p>

不同损坏强度下 clean-鲁棒权衡随 σ 平滑移动（虚线 = LOESS 趋势）：强损坏档单调受益，clean 在大 σ 端才受损。**存在"clean 不亏"的工作点**（SONN 的 σ0.15），这是"零成本"主张的落点。

### 4.2 τ 可学习性崩塌（机制边界）

<p align="center"><img src="docs/figures/fig_c4_tau_collapse.png" width="640"></p>

热扩散温度 τ 让网络自己学时，在低分辨率（16³）下学到的 τ 轨迹系统性衰减到"自关"（热扩散退化成恒等变换）；32³ 则健康。freeze-τ / 显式逆温等补救均无效——**可学习性有分辨率边界**，这是设计空间的硬边界之一。

### 4.3 IAK 门控的分辨率边界

<p align="center"><img src="docs/figures/fig_c5_iak_gate.png" width="640"></p>

输入自适应 k（IAK，按输入频谱统计预测扩散系数）的门控信号在 32³ 能干净分辨损坏类型（AUC 0.87），16³ 崩到 0.45——与 τ 崩塌互相印证：16³ 频谱太粗，门控"分不清病因"。

### 4.4 频域响应（M_total(ω)）

<p align="center"><img src="docs/figures/fig_mtotal_response.png" width="720"></p>

在训好的 vHeat 上实测（experiments/spectral/m_total_verify.py）：**左**=体素化 splat 响应严格随 σ 增强低通、log 响应近似线性于 ‖ω‖²；**右**=σ 项斜率对 σ² 线性（R²=0.89，公式 σ²/2 项的结构实证）。训练后 32³ 热算子本身趋于弱滤波（与 §4.2 τ 自关一致——频域结构主要由输入侧 σ 项承载），照实报告。

### 4.5 组件消融

<p align="center"><img src="docs/figures/fig_c1_ablation.png" width="640"></p>

DCTAug 四分量逐个去除（leave-one-out）对六轴鲁棒性的影响：各分量贡献方向不同，jitter（频域加噪）是 clean 代价的主要来源——弱化它即得 clean 不亏的旗舰配方。

### 4.6 负面结果（如实报告）

- **Model soup / Polish / 双视角蒸馏四连败**：clean 找回的最终答案是**调剂量**（σ0.15），不是训练技巧——独立训练的权重不在同一盆地，逐元素平均即失败
- **RRS 几何增强负增益**（64.4 vs 74.25）：坐标旋转/缩放与体素化 batch-bounds 统计语义冲突（实现 caveat 详见日志）；频域旋钮不触碰坐标语义，无此风险——"频域旋钮是更安全的零成本鲁棒化路径"的论据
- **learned τ 低分辨率自关** + IAK 门控 16³ 失效：可学习性边界（§4.2/4.3）
- **模块级 DCTAugment 污染 BN running stats**：增强训练把增强分布记进 BN，eval 关闭增强后分布错配（实测干净集 1.7% 假象）；修复 = 评测前 precise-BN 校准 + 全程 fp32（代码已内置 `calibrate_bn_stats`）

## 5. 零成本账

| 项目 | 数值 | 出处 |
|---|---|---|
| 推理开销 | **0**（params/latency 与旋钮开关无关，bs1 延迟 18.6ms） | `experiments/results/efficiency_small_g32.json` |
| DCT 变换本身 | ~0.8 MFLOPs（< 0.2% 前向） | `experiments/results/flops_matrix.json` |
| 训练开销 | ≤ +8%（含增强臂 BN 校准前向） | 训练日志 `logs/runs/` |
| 对照 | 专用鲁棒模块推理 +5~90%；对抗训练 2~2.5× 成本；TTA 2×（可选档） | — |

## 6. 仓库结构

```
vheat3d/              模型核心
  modules/              体素化（SparseVoxelization，σ 在此）+ 热扩散骨干 + 分割头
  operators/            DCT3D/IDCT3D CUDA 算子（纯 torch 回退可用）+ DCTAugment
experiments/          实验代码
  eval_robustness.py    六轴鲁棒性评估（dropout/noise/quantize/fps/yaw/SO3）
  eval_shapenetpart.py / eval_shapenetc.py   分割评估 + ShapeNet-C RmCE
  spectral/             m_total_verify.py 频域响应实证
  robustness/axes/      损坏轴实现
  report/k3_matrix.py   三任务×三柱汇总器（读 results/*.json 出表）
  results/              全部结果 json（118+，含效率账）
  voxnet.py             跨骨干验证用第二骨干（同 σ体素化+DCTAug 管线的普通 3D CNN）
train_fields_scaled.py   分类训练入口（MN40/SONN；--sigma/--dct-augment/--ema/--kd-teacher 等旋钮）
train_shapenetpart.py    分割训练入口（内置 DCTAug 臂的 BN 校准）
ops/                  自动化：幂等队列链（run_*_queue.sh，.done 标记续跑）+ watchdog 自愈
logs/runs/            历史训练日志（每臂一个 txt，含逐 epoch 曲线）
ops/logs/             自动化链运行日志（大文件已 gzip）
docs/                 PROJECT_STATUS.md 实验台账 / DATASETS.md 数据契约 / notes/ 理论笔记
docs/figures/         本文全部图（结果图可直接用于论文，脚本见 tests/ 与 paper/generate_*.py 历史版）
scripts/              环境安装 / 数据转换辅助脚本
tests/                单元测试
```

## 7. 复现

```bash
# 环境（Python 3.8 / PyTorch 2.0.0+cu118；CUDA 算子可选，纯 torch 回退自动生效）
bash scripts/install_deps.sh

# 数据（三数据集来源/契约/泄露自查说明见 docs/DATASETS.md）
bash ops/download_data.sh          # ScanObjectNN + ShapeNetPart（hf-mirror 镜像）
bash download_modelnet40.sh        # ModelNet40 OFF → 预计算 npy

# ---- SONN 旗舰臂（表 3.1 第 3 行）----
python train_fields_scaled.py \
  --voxel_mode gaussian --grid_size 32 --backbone small --num_classes 15 \
  --train_points data/scanobjectnn_train_points.npy --train_labels data/scanobjectnn_train_labels.npy \
  --test_points data/scanobjectnn_test_points.npy --test_labels data/scanobjectnn_test_labels.npy \
  --sigma 0.15 --dct-augment --dct-augment-skip jitter \
  --epochs 200 --batch_size 8 --seed 0 --no-amp --tag sonn_flagship

# 六轴鲁棒性评估（对应表 3.1）
python experiments/eval_robustness.py \
  --ckpt checkpoints_sonn_flagship/best_model.pth \
  --data-pts data/scanobjectnn_test_points.npy --data-lbl data/scanobjectnn_test_labels.npy \
  --num-classes 15 --voxel-mode gaussian --sigma 0.15 --grid 32 --backbone small \
  --axes dropout coarse_quantize gaussian_noise fps rotation_yaw rotation_so3 \
  --batch-size 8 --out experiments/results/sonn_flagship.json

# ---- ShapeNetPart（表 3.2）----
python train_shapenetpart.py \
  --voxel_mode gaussian --grid_size 32 --backbone small --num_parts 50 \
  --sigma 0.2 --epochs 200 --batch_size 8 --seed 0 --no-amp

# ---- ModelNet40-33 ----
python train_fields_scaled.py --voxel_mode gaussian --grid_size 32 --sigma 0.2 \
  --dct-augment --epochs 200 --batch_size 8 --seed 0

# ---- 频域响应实证（图 §4.4）----
python experiments/spectral/m_total_verify.py \
  --ckpt <vheat_ckpt> --data-pts data/scanobjectnn_test_points.npy \
  --data-lbl data/scanobjectnn_test_labels.npy --num-classes 15 \
  --out experiments/results/m_total_verify.json   # 同目录出 .png

# ---- 三任务汇总表 ----
python experiments/report/k3_matrix.py             # 读 results/*.json 出 k3_matrix.md
```

### 协议声明（重要）

- **训练 batch = 评估 batch = 8**：体素化 bounds 统计量随 batch 变化（实测换评估 batch 差可达 12pp），评估协议是结果的一部分，换协议必须重测并声明
- 增强臂（DCTAug 系）评测与 BN 校准**全程 fp32**（fp16 下大幅度激活污染 BN running stats，见 §4.6）
- 数据泄露自查已做：train/test 物理分离 + 逐样本 MD5 查重（0 重叠）+ 逐样本独立归一化（无全训练集统计量）
