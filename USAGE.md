# USAGE — 从零开始运行 3D-vHeat

## 环境要求

| 组件 | 最低要求 |
|------|----------|
| GPU | NVIDIA GPU, 8 GB+ VRAM (推荐 16 GB) |
| CUDA | 11.x+ |
| Python | 3.8+ |
| 磁盘 | 15 GB+ (数据集 + 输出) |

---

## 1. 获取代码

```bash
# 解压代码压缩包
unzip 3dvheat-full.zip
cd 3dvheat-full
```

## 2. 安装依赖

```bash
pip install -r requirements.txt
```

如果已有 PyTorch，确保安装的是 GPU 版本。验证：

```bash
python3 -c "import torch; print(torch.cuda.is_available())"
```

输出应为 `True`。

## 3. 准备 ModelNet40 数据集

### 3.1 下载原始 OFF 文件

从 [ModelNet40 官网](https://modelnet.cs.princeton.edu/) 下载 `ModelNet40.zip`（约 2.5 GB），或使用脚本：

```bash
# 需要安装 kaggle CLI，或者直接从 Princeton 下载
# 手动下载后：
mkdir -p data/ModelNet40
cd data/ModelNet40
# 解压 ModelNet40.zip 到此目录，目录结构应为：
#   data/ModelNet40/
#     airplane/
#       train/  (包含 .off 文件)
#       test/
#     bathtub/
#     ...
cd ../..
```

确保每个类别下有 `train/` 和 `test/` 子目录，内含 `.off` 文件。

### 3.2 转换为 NPY 格式

```bash
python3 data/convert_modelnet40.py \
    --input_dir /path/to/ModelNet40 \
    --output_dir ./data \
    --num_points 1024 \
    --save_npy
```

参数说明：
- `--input_dir`：ModelNet40 OFF 文件根目录（包含各类别文件夹）
- `--output_dir`：NPY 输出目录（默认为 `./data`）
- `--num_points`：每个点云采样点数（默认 1024）
- `--save_npy`：保存 NPY 格式（训练脚本需要）

转换完成后 `data/` 下应有 4 个文件：

```
modelnet40_train_points.npy
modelnet40_train_labels.npy
modelnet40_test_points.npy
modelnet40_test_labels.npy
```

**关键**：转换脚本使用 **表面均匀采样**（face-area-weighted + 重心坐标），而不是简单的顶点随机采样，这是达到最佳精度的必要条件。

转换约需 5-10 分钟（线程池 8 并发），完成后会输出：
```
train: 7589 samples, points=(7589, 1024, 3)
test: 1860 samples, points=(1860, 1024, 3)
```

### 3.3 使用预转换文件

如果已有已转换的 `.npy` 文件，直接放入 `data/` 目录即可，跳过 3.1-3.2。

---

## 4. 训练

### 4.1 基本训练

```bash
python3 train_fields.py \
    --voxel_mode gaussian \
    --sigma 0.2 \
    --epochs 200 \
    --lr 1e-3 \
    --batch_size 16 \
    --tag gaussian_surface
```

参数说明：
- `--voxel_mode`：体素化模式，可选 `gaussian` / `binary` / `sdf`
- `--sigma`：高斯核标准差（默认 0.05，推荐 0.2）
- `--epochs`：训练轮数（默认 200）
- `--lr`：学习率（默认 1e-3）
- `--batch_size`：批次大小（根据 GPU 显存调整，默认 8）
- `--tag`：保存和日志文件名后缀

### 4.2 多尺度训练

```bash
python3 train_fields_scaled.py \
    --voxel_mode gaussian \
    --sigma 0.2 \
    --grid_size 32 \
    --backbone small
```

- `--grid_size`：体素网格大小，可选 16 / 32 / 64
- `--backbone`：骨干网络大小，可选 tiny / small / medium / large / xlarge

### 4.3 训练输出

训练过程中会实时打印每个 epoch 的 loss 和准确率，例如：

```
Epoch 193 | train_loss=1.2151 train_acc=99.92% test_acc=82.47% lr=2.22e-06 time=27118s
  ★ New best: 82.47% at epoch 193
```

输出文件：
- `checkpoints_fields_{tag}/best_model.pth`：最优模型权重
- `logs_fields_{tag}.txt`：完整训练日志

---

## 5. 推理

```bash
python3 inference.py --model_path checkpoints_fields_gaussian_surface/best_model.pth
```

---

## 6. 复现最佳结果

```bash
# 最佳配置：82.47%
python3 train_fields.py \
    --voxel_mode gaussian \
    --sigma 0.2 \
    --epochs 200 \
    --lr 1e-3 \
    --batch_size 16 \
    --tag gaussian_surface
```

训练时间约 7-8 小时（RTX 4070 Ti SUPER，batch_size=16）。

---

## 完整一键流程

```bash
# 1. 解压代码
unzip 3dvheat-full.zip
cd 3dvheat-full

# 2. 安装依赖
pip install -r requirements.txt

# 3. 验证 GPU
python3 -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

# 4. 准备数据（确保 data/ModelNet40/ 下有 OFF 文件）
python3 data/convert_modelnet40.py \
    --input_dir ./data/ModelNet40 \
    --output_dir ./data \
    --num_points 1024 \
    --save_npy

# 5. 训练
python3 train_fields.py \
    --voxel_mode gaussian \
    --sigma 0.2 \
    --epochs 200 \
    --lr 1e-3 \
    --batch_size 16 \
    --tag gaussian_surface
```
