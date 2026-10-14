# 3dvheat-ext 管线扩展设计规范（workflow 施工图）

> 分支 `ext/scanobjectnn-segmentation` @ /srv/3dvheat-ext。原仓库只读；所有新代码在克隆内。
> 训练协议铁律：训练 batch = 评估 batch；对齐 e7 配对协议（32³ / bs8 / small / σ=0.05 / 100ep / seed0 起步）。
> 通用纪律：TDD（测试先写）、每完成一个模块 git commit、结果进 manifest。

## 线 A：ScanObjectNN 分类（预计 0.5-1 天）

**数据（2026-09-24 契约更正，旧口径 11,836/2,884/16 类作废删除）**：官方主基准 **PB_T50_RS（augmentedrot_scale75 变体）：11,416 train / 2,882 test / 15 类（标签 0-14）**，2,048 点。数据源 = cminst/ScanObjectNN HF 镜像下载的完整官方 h5；2019 旧版 zip（2,309/581，其 PB_T50_RS test 为空壳）仅留档，**禁止用作数据源**。取 xyz（不用法线）。

**新文件**：
- `data/scanobjectnn.py`：h5 → npy 转换脚本（对齐 `modelnet40_*.npy` 格式：`scanobjectnn_train_points.npy` (11416,1024,3) 下采样到 1024 点 + `_labels.npy`；test (2882,1024,3)），一次转换落盘，训练走现有 npy 通道
- `data/test_scanobjectnn.py`：转换正确性测试（数量 11416/2882、点数、标签范围 0-14，15 类）
- `experiments/run_scanobjectnn_train.sh`：训练 + 评估链（幂等，setsid 就绪）

**训练配置**（对齐 e7）：`train_fields_scaled.py --grid_size 32 --voxel_mode gaussian --sigma 0.05 --backbone small --batch_size 8 --epochs 100 --seed 0 --num_classes 15`，数据经 `--train_points/--train_labels/--test_points/--test_labels` 指向 scanobjectnn npy（默认值保持 ModelNet40 原行为）。第二臂（方向验证后）：σ=0.2（旗舰剂量）。
**评估**：`eval_robustness.py` 自建 6 轴（dropout/coarse_quantize/gaussian_noise/fps/rotation_yaw/rotation_so3），bs=8 与训练一致。
**备份点**：转换完成 commit；训练完成 checkpoint tar 至 /srv/backup_3dvheat_ext/。

## 线 B：ShapeNetPart 分割 + ShapeNet-C（预计 1.5-2 天）

**数据**：`shapenetpart_v0.zip` → 16 类 / 50 部件，官方 train/test split（14,006/2,874 形状），点数不定（~2,000 点/形状）。采样至 2,048 点 + 部件标签最近邻回填。
**ShapeNet-C**：不下载——用 PointCloud-C 官方损坏定义（github.com/antao97/PointCloudDatasets 附 corruption 代码，GitHub 可达）在 ShapeNetPart **test 集**上生成 7 损坏 × 5 severity（与 ModelNet-C 协议一致，mCE 按 PointNet++ 参考归一）。

**新文件**：
- `vheat3d/segmentation/`（新包）：
  - `head.py`：分割头——多尺度体素特征（stage2 16³ C=128 + stage3 8³ C=256 + stage4 4³ C=512）反卷积上采样拼接 → 1×1×1 conv → 逐体素 logits → trilinear 采样回逐点。参数量控制在 <5M
  - `loss.py`：逐点交叉熵 + 类别权重（部件不平衡）
  - `__init__.py`
- `data/shapenetpart.py`：解析 `.pts`/`seg` 文件 + 采样 + split；缓存 npy
- `train_shapenetpart.py`：训练脚本（复用 `train_fields_scaled.py` 骨架，换 head/loss/指标）
- `experiments/eval_shapenetpart.py`：clean mIoU（instance mIoU + class mIoU 双口径）
- `experiments/gen_shapenetc.py`：损坏生成（7×5）+ `experiments/eval_shapenetc.py`：mCE（DGCNN 或 PointNet++ per-severity 参考）
- `tests/test_segmentation_{head,loss,data}.py`：形状/梯度/指标口径测试
- `experiments/run_shapenetpart.sh`：训练→评估链

**训练配置**：32³ 起步（bs4-8 冒烟定）；若显存富余且 mIoU <55% 再试 64³/bs2。100ep 起步看曲线。
**对照数字**：PointNet 83.7 / PointNet++ 85.1 mIoU（instance）；ShapeNet-C mCE 参考 PointMAE/APCT。预期口径：v1 目标 instance mIoU ≥80% 即可信（专用 SOTA ~86-87%，我们卖机制迁移不是刷 SOTA）。
**备份点**：head 通过测试 commit；每个 epoch ckpt 落盘；训练完 tar。

## 挂链与自治（两线合流后）

- 每条线一个 `setsid` 链：训练 → 自动评估 → 自动 tar 备份 → 写 status 标记
- watchdog（已有 crontab */30）扩展：检测训练进程死亡且无完成标记 → 自动重挂（幂等）→ ALERT
- 完成判据写进脚本（.done 文件），人工只需看 `ops/status.log`

## 验收门控（防自欺，预注册）

- ScanObjectNN：clean acc ≥75%（低于此先查管线再谈结论）
- ShapeNetPart：instance mIoU ≥75%（管线正确性门控）；ShapeNet-C：mCE 出数即可（首篇口径"有鲁棒性数据"）
- 任何门控不过 → 先修管线，禁止带病下结论
