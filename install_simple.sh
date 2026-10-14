#!/bin/bash

# 3D-vHeat 简化安装脚本
# 安装 PyTorch（GPU 版本），配置环境

set -e  # 遇到错误立即退出

echo "=========================================="
echo "3D-vHeat 简化安装"
echo "=========================================="
echo ""

# 检测 CUDA 版本
echo "检测 CUDA 版本..."
if command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version | grep "release" | sed 's/.*release //' | sed 's/,.*//')
    echo "✓ CUDA 版本: $CUDA_VERSION"
else
    echo "警告: 未检测到 CUDA Toolkit"
    CUDA_VERSION="unknown"
fi
echo ""

# 检测 GPU
echo "检测 GPU..."
if command -v nvidia-smi &> /dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
    echo "✓ GPU: $GPU_NAME"
else
    echo "警告: 未检测到 GPU"
    GPU_NAME="unknown"
fi
echo ""

# 安装 PyTorch（GPU 版本）
echo "安装 PyTorch（GPU 版本）..."
echo "注意：这可能需要 5-15 分钟"
echo ""

# 根据 CUDA 版本选择 PyTorch 版本
if [[ "$CUDA_VERSION" == "10.1"* ]] || [[ "$CUDA_VERSION" == "10.0"* ]]; then
    # CUDA 10.1 使用 PyTorch 1.7.1
    echo "使用 PyTorch 1.7.1（兼容 CUDA 10.1）"
    pip3 install torch==1.7.1 torchvision==0.8.2 torchaudio==0.7.2
elif [[ "$CUDA_VERSION" == "11.0"* ]]; then
    # CUDA 11.0 使用 PyTorch 1.7.1
    echo "使用 PyTorch 1.7.1（兼容 CUDA 11.0）"
    pip3 install torch==1.7.1 torchvision==0.8.2 torchaudio==0.7.2
elif [[ "$CUDA_VERSION" == "11.1"* ]]; then
    # CUDA 11.1 使用 PyTorch 1.8.1
    echo "使用 PyTorch 1.8.1（兼容 CUDA 11.1）"
    pip3 install torch==1.8.1 torchvision==0.9.1 torchaudio==0.8.1
elif [[ "$CUDA_VERSION" == "11.8"* ]]; then
    # CUDA 11.8 使用 PyTorch 1.12.1
    echo "使用 PyTorch 1.12.1（兼容 CUDA 11.8）"
    pip3 install torch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1
else
    # 其他版本使用最新 PyTorch
    echo "使用最新 PyTorch 版本"
    pip3 install torch torchvision torchaudio
fi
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

# 安装其他依赖
echo "安装其他依赖..."
pip3 install numpy scipy tqdm matplotlib seaborn scikit-learn tensorboard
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

# 创建必要的目录
echo "创建目录..."
mkdir -p checkpoints
mkdir -p logs
mkdir -p inference_results
mkdir -p data
echo "✓ 目录创建完成"
echo ""

echo "=========================================="
echo "安装完成！"
echo "=========================================="
echo ""
echo "下一步："
echo "  1. 运行快速训练: python3 train_classification.py --dataset synthetic --epochs 10"
echo "  2. 或运行示例: python3 examples.py"
echo "  3. 查看训练指南: cat TRAINING_GUIDE.md"
echo ""
