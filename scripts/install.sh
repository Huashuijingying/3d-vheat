#!/bin/bash

# 3D-vHeat 完整安装脚本（Python 3.8 兼容版）

set -e  # 遇到错误立即退出

echo "=========================================="
echo "3D-vHeat 完整安装脚本"
echo "=========================================="
echo ""

# 检测 CUDA 版本
echo "检测 CUDA 版本..."
if command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version | grep "release" | sed 's/.*release //' | sed 's/,.*//')
    echo "✓ CUDA 版本: $CUDA_VERSION"
else
    echo "警告: 未检测到 CUDA Toolkit"
    echo "如果您的系统有 GPU，请安装 CUDA Toolkit"
    CUDA_VERSION="unknown"
fi
echo ""

# 步骤 1: 安装 pip
echo "=========================================="
echo "步骤 1: 安装 pip"
echo "=========================================="
echo ""

if ! python3 -m pip --version &> /dev/null; then
    echo "pip 未安装，正在安装..."
    
    # 使用 Python 3.8 兼容的 get-pip.py
    echo "下载 get-pip.py（Python 3.8 兼容版）..."
    wget https://bootstrap.pypa.io/pip/3.8/get-pip.py -O /tmp/get-pip.py
    
    echo "安装 pip..."
    python3 /tmp/get-pip.py
    
    # 升级 pip
    echo "升级 pip..."
    python3 -m pip install --upgrade pip
    
    echo "✓ pip 安装成功"
    python3 -m pip --version
else
    echo "✓ pip 已安装"
    python3 -m pip --version
fi
echo ""

# 步骤 2: 安装 PyTorch（GPU 版本）
echo "=========================================="
echo "步骤 2: 安装 PyTorch（GPU 版本）"
echo "=========================================="
echo ""

# 根据 CUDA 版本选择 PyTorch 版本
if [[ "$CUDA_VERSION" == "10.1"* ]] || [[ "$CUDA_VERSION" == "10.0"* ]]; then
    # CUDA 10.1 使用 PyTorch 1.7.1
    TORCH_VERSION="1.7.1"
    TORCH_CUDA="cu101"
    echo "使用 PyTorch 1.7.1（兼容 CUDA 10.1）"
elif [[ "$CUDA_VERSION" == "10.2"* ]]; then
    TORCH_VERSION="1.8.1"
    TORCH_CUDA="cu102"
    echo "使用 PyTorch 1.8.1（兼容 CUDA 10.2）"
elif [[ "$CUDA_VERSION" == "11.0"* ]]; then
    TORCH_VERSION="1.7.1"
    TORCH_CUDA="cu110"
    echo "使用 PyTorch 1.7.1（兼容 CUDA 11.0）"
elif [[ "$CUDA_VERSION" == "11.1"* ]]; then
    TORCH_VERSION="1.8.1"
    TORCH_CUDA="cu111"
    echo "使用 PyTorch 1.8.1（兼容 CUDA 11.1）"
elif [[ "$CUDA_VERSION" == "11.3"* ]]; then
    TORCH_VERSION="1.10.1"
    TORCH_CUDA="cu113"
    echo "使用 PyTorch 1.10.1（兼容 CUDA 11.3）"
elif [[ "$CUDA_VERSION" == "11.6"* ]] || [[ "$CUDA_VERSION" == "11.7"* ]]; then
    TORCH_VERSION="1.12.1"
    TORCH_CUDA="cu116"
    echo "使用 PyTorch 1.12.1（兼容 CUDA 11.6/11.7）"
elif [[ "$CUDA_VERSION" == "11.8"* ]]; then
    TORCH_VERSION="2.0.0"
    TORCH_CUDA="cu118"
    echo "使用 PyTorch 2.0.0（兼容 CUDA 11.8）"
elif [[ "$CUDA_VERSION" == "12.0"* ]] || [[ "$CUDA_VERSION" == "12.1"* ]]; then
    TORCH_VERSION="2.0.0"
    TORCH_CUDA="cu121"
    echo "使用 PyTorch 2.0.0（兼容 CUDA 12.x）"
else
    echo "警告: CUDA 版本 $CUDA_VERSION 可能不被完全支持"
    echo "使用 PyTorch 1.7.1（兼容 CUDA 10.1）"
    TORCH_VERSION="1.7.1"
    TORCH_CUDA="cu101"
fi
echo ""

echo "安装 PyTorch $TORCH_VERSION（GPU 版本: $TORCH_CUDA）..."
python3 -m pip install torch==$TORCH_VERSION torchvision==0.8.2 torchaudio==0.7.2
echo ""

# 验证 PyTorch 安装
echo "验证 PyTorch 安装..."
python3 << 'EOF'
import torch
print(f"✓ PyTorch 版本: {torch.__version__}")
print(f"✓ CUDA 可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"✓ CUDA 版本: {torch.version.cuda}")
    print(f"✓ GPU 数量: {torch.cuda.device_count()}")
    print(f"✓ GPU 名称: {torch.cuda.get_device_name(0)}")
else:
    print("⚠ 警告: CUDA 不可用，将使用 CPU")
EOF
echo ""

# 步骤 3: 安装其他依赖
echo "=========================================="
echo "步骤 3: 安装其他依赖"
echo "=========================================="
echo ""

python3 -m pip install numpy==1.21.0 scipy==1.7.0 tqdm==4.62.0 matplotlib==3.4.0 seaborn==0.11.0 scikit-learn==0.24.0 tensorboard==2.8.0
echo ""

# 验证所有依赖
echo "验证依赖安装..."
python3 << 'EOF'
import sys
packages = {
    'torch': 'PyTorch',
    'numpy': 'NumPy',
    'scipy': 'SciPy',
    'tqdm': 'tqdm',
    'matplotlib': 'Matplotlib',
    'seaborn': 'Seaborn',
    'sklearn': 'scikit-learn',
    'tensorboard': 'TensorBoard'
}

all_ok = True
for module, name in packages.items():
    try:
        mod = __import__(module)
        version = getattr(mod, '__version__', 'unknown')
        print(f"✓ {name}: {version}")
    except ImportError:
        print(f"✗ {name}: 未安装")
        all_ok = False

if not all_ok:
    print("\n错误: 部分依赖安装失败")
    sys.exit(1)
else:
    print("\n✓ 所有依赖安装成功！")
EOF
echo ""

# 步骤 4: 创建必要的目录
echo "=========================================="
echo "步骤 4: 创建必要的目录"
echo "=========================================="
echo ""

mkdir -p checkpoints
mkdir -p logs
mkdir -p inference_results
mkdir -p data
echo "✓ 目录创建完成"
echo ""

# 步骤 5: 测试代码
echo "=========================================="
echo "步骤 5: 测试代码"
echo "=========================================="
echo ""

echo "测试 3D-vHeat 导入..."
python3 << 'EOF'
try:
    import vheat3d
    print(f"✓ 3D-vHeat 导入成功")
    print(f"✓ 版本: {vheat3d.__version__}")
    print(f"✓ CUDA Tiles 可用: {vheat3d.CUDA_TILES_AVAILABLE}")
except Exception as e:
    print(f"✗ 导入失败: {e}")
    import sys
    sys.exit(1)
EOF
echo ""

# 步骤 6: 运行快速训练测试
echo "=========================================="
echo "步骤 6: 运行快速训练测试（可选）"
echo "=========================================="
echo ""

echo "是否运行快速训练测试（10 epochs）？"
echo "这将："
echo "  - 生成合成数据"
echo "  - 训练 3D-vHeat 模型"
echo "  - 保存最佳模型"
echo "  - 预计时间：5-10 分钟"
echo ""
read -p "是否继续？(y/n): " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "开始训练测试..."
    echo ""
    
    python3 train_classification.py \
        --dataset synthetic \
        --num_classes 10 \
        --batch_size 16 \
        --epochs 10 \
        --lr 0.001 \
        --hidden_channels 64 \
        --num_layers 4 \
        --grid_size 32 32 32 \
        --dropout 0.5
    
    echo ""
    echo "✓ 训练测试完成！"
else
    echo "跳过训练测试"
fi
echo ""

echo "=========================================="
echo "安装完成！"
echo "=========================================="
echo ""
echo "环境信息："
echo "  CUDA 版本: $CUDA_VERSION"
echo "  PyTorch 版本: $TORCH_VERSION"
echo "  所有依赖已安装"
echo ""
echo "下一步："
echo "  1. 运行训练: python3 train_classification.py"
echo "  2. 运行示例: python3 examples.py"
echo "  3. 查看文档: cat TRAINING_GUIDE.md"
echo ""
