#!/bin/bash

# 3D-vHeat 依赖安装脚本（Python 3.8 兼容版本）

set -e  # 遇到错误立即退出

echo "=========================================="
echo "3D-vHeat 依赖安装"
echo "=========================================="
echo ""

# 检查 Python 版本
echo "检查 Python 版本..."
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python 版本: $PYTHON_VERSION"
echo ""

# 检查并安装 pip
echo "检查 pip..."
if ! python3 -m pip --version &> /dev/null; then
    echo "pip 未安装，正在安装..."
    
    # 根据Python版本选择合适的 get-pip.py
    if [[ "$PYTHON_VERSION" == "3.8"* ]]; then
        PIP_URL="https://bootstrap.pypa.io/pip/3.8/get-pip.py"
        echo "使用 Python 3.8 兼容的 pip 安装脚本"
    else
        PIP_URL="https://bootstrap.pypa.io/get-pip.py"
        echo "使用标准 pip 安装脚本"
    fi
    
    # 下载并安装 pip
    if command -v wget &> /dev/null; then
        wget "$PIP_URL" -O /tmp/get-pip.py
    elif command -v curl &> /dev/null; then
        curl "$PIP_URL" -o /tmp/get-pip.py
    else
        echo "错误: 需要 wget 或 curl 来安装 pip"
        echo "请手动安装 pip:"
        echo "  sudo apt update"
        echo "  sudo apt install python3-pip"
        exit 1
    fi
    
    python3 /tmp/get-pip.py
    echo "✓ pip 安装成功"
else
    echo "✓ pip 已安装"
    python3 -m pip --version
fi
echo ""

# 升级 pip
echo "升级 pip..."
python3 -m pip install --upgrade pip
echo ""

# 安装 PyTorch（CPU 版本，适合快速测试）
echo "安装 PyTorch（CPU 版本）..."
python3 -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
echo ""

# 验证 PyTorch 安装
echo "验证 PyTorch 安装..."
python3 -c "import torch; print(f'✓ PyTorch 版本: {torch.__version__}')" || {
    echo "错误: PyTorch 安装失败"
    exit 1
}
echo ""

# 安装其他依赖
echo "安装其他依赖..."
python3 -m pip install numpy scipy tqdm matplotlib seaborn scikit-learn tensorboard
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
echo "依赖安装完成！"
echo "=========================================="
echo ""
echo "下一步："
echo "  1. 运行快速训练: python3 examples.py（选择示例 1）"
echo "  2. 或运行训练脚本: python3 train_classification.py --dataset synthetic --epochs 10"
echo "  3. 查看训练指南: cat TRAINING_GUIDE.md"
echo ""
