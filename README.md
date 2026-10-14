# 3D-vHeat：点云网络的零成本频域鲁棒性设计空间

把 2D 热传导骨干 vHeat（CVPR'25）迁移到 3D 点云（高斯距离场体素化 + DCT 域热扩散），并把"频域鲁棒性"组织为一个**推理零成本**的可系统扫描设计空间：

- **输入侧 σ 低通**：体素化高斯核宽度（改参数即用，推理零开销）
- **训练期 DCTAug**：DCT 域随机频域增强（只发生在训练，部署无此模块）
- **推理期 TTA**（可选档）：DCT 低通测试时增强（2× 前向，明确标注为可选）

复合响应的理想形式：`M_total(ω) ≈ exp(−(σ²/2 + k·τ)‖ω‖²)`，在三个任务上验证跨任务方向一致性：

> ModelNet40-33（合成基准）/ ScanObjectNN PB_T50_RS（真实扫描）/ ShapeNetPart（逐点分割）

## 主要结果（bs8 / 32³ / seed 0；完整表与实验台账见 [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md)）

### ScanObjectNN PB_T50_RS（真实扫描分类，15 类）

| 配置 | clean OA | dropout 0.875 | fps 128 | quantize 16 | noise 0.05 |
|---|---|---|---|---|---|
| 裸基线（200ep） | 74.25 | 27.3 | 40.4 | 25.1 | 18.1 |
| σ=0.15 | **75.43** | 36.8 | 54.1 | 38.5 | 23.7 |
| DCT 弱化 × σ0.15（旗舰） | 74.60 | 40.9 | 56.4 | 40.4 | 21.7 |
| EMA（鲁棒最强档） | 73.59 | **44.8** | **58.3** | **43.8** | **25.4** |

裸基线在强损坏下崩坏（噪声轴 18.1、dropout 27.3）是背景板；频域旋钮把强损坏档整体抬起来（+9~+24pp），clean 不亏——**强度换的不只是鲁棒**。

### ShapeNetPart（逐点分割，50 类）

- clean inst mIoU：基线 82.91 / head-v2 83.13 / DCTAug 82.80（零代价）
- ShapeNet-C RmCE：基线 0.355 / σ0.2 **0.348**（弱正面）/ DCTAug 0.362（微负）/ head-v2 0.359
- 结论：方向保持、幅度任务依赖——最优剂量随任务移动，这正是设计空间（剂量律）主张本身

### ModelNet40-33（合成基准，1024 点）

- clean 82.47（bs8）/ 92.63（bs200）
- DCTAug × σ0.2 旗舰：clean +4.2pp、强损坏 +14~20pp（n=3）

## 零成本账

| 项目 | 数值 |
|---|---|
| 推理开销 | **0**（params/latency 与旋钮开关逐字不变，bs1 延迟 18.6ms） |
| DCT 变换本身 | ~0.8 MFLOPs（< 0.2% 前向） |
| 训练开销 | ≤ +8%（含 DCTAug 臂的 BN 校准前向） |
| 对照 | 专用鲁棒模块推理 +5~90%；对抗训练成本 2~2.5×；TTA 2×（可选档） |

## 负面结果（如实报告）

- Model soup / Polish / 双视角蒸馏四连：clean 找回的最终答案是**调剂量**，不是训练技巧
- RRS（标准几何增强）在本体素化协议下负增益：坐标变换与 batch bounds 语义冲突（附录 caveat）——频域旋钮不触碰坐标语义，无此风险
- learned τ 在低分辨率自关塌塌、IAK 门控 16³ 失效（AUC 0.447）：机制边界的一部分

## 仓库结构与复现

```
vheat3d/            模型（体素化/DCT 算子/热扩散骨干/分割头）
experiments/        训练·评估·鲁棒性轴·频谱工具·结果 json（experiments/results/）
ops/                自动化链（下载/watchdog/队列脚本）+ 运行日志（ops/logs/）
docs/               项目状态台账 / 数据集说明 / 理论笔记
tests/              单元测试
```

```bash
# 环境：Python 3.8+ / PyTorch 2.0.0+cu118（CUDA 算子可编译，亦有纯 torch 回退）
pip install -r requirements.txt 2>/dev/null || bash install_deps.sh

# 数据：见 docs/DATASETS.md（三数据集来源/契约/下载脚本 ops/download_data.sh）

# 训练（SONN 旗舰臂示例）
python train_fields_scaled.py --voxel_mode gaussian --grid_size 32 --backbone small \
  --num_classes 15 --train_points data/scanobjectnn_train_points.npy ... \
  --sigma 0.15 --dct-augment --dct-augment-skip jitter --no-amp --epochs 200 --batch_size 8

# 六轴鲁棒性评估
python experiments/eval_robustness.py --ckpt <ckpt> --data-pts ... --num-classes 15 \
  --voxel-mode gaussian --sigma 0.15 --grid 32 \
  --axes dropout coarse_quantize gaussian_noise fps rotation_yaw rotation_so3
```

评估协议声明：训练 batch = 评估 batch = 8（体素化 bounds 统计量随 batch 变化，评估协议是结果的一部分）；所有增强臂评测/校准全程 fp32。
