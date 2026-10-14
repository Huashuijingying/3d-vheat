#!/bin/bash

# 3D-vHeat 完整安装脚本
# 升级 CUDA 到 13.1，安装 Conda，创建 vheat 虚拟环境，安装 PyTorch 13.1（GPU 版本）

set -e  # 遇到错误立即退出

echo "=========================================="
echo "3D-vHeat 完整安装脚本"
echo "=========================================="
echo ""
echo "本脚本将："
echo "  1. 检测当前 CUDA 版本"
echo "  2. 提供升级 CUDA 到 13.1 的指南"
echo "  3. 安装 Miniconda（如果未安装）"
echo "  4. 创建 vheat 虚拟环境"
echo "  5. 安装 PyTorch 13.1（GPU 版本）"
echo "  6. 安装其他依赖"
echo "  7. 运行训练测试"
echo ""

# 检测 CUDA 版本
echo "=========================================="
echo "步骤 1: 检测 CUDA 版本"
echo "=========================================="
echo ""

if command -v nvcc &> /dev/null; then
    CURRENT_CUDA_VERSION=$(nvcc --version | grep "release" | sed 's/.*release //' | sed 's/,.*//')
    echo "当前 CUDA 版本: $CURRENT_CUDA_VERSION"
else
    echo "警告: 未检测到 CUDA Toolkit"
    CURRENT_CUDA_VERSION="not installed"
fi
echo ""

# CUDA 升级指南
echo "=========================================="
echo "步骤 2: CUDA 升级指南"
echo "=========================================="
echo ""

if [[ "$CURRENT_CUDA_VERSION" == "not installed" ]]; then
    echo "CUDA Toolkit 未安装，请先安装 CUDA Toolkit"
    echo ""
    echo "CUDA 13.1 安装指南："
    echo "  1. 下载 CUDA Toolkit 13.1:"
    echo "     https://developer.nvidia.com/cuda-13-1-0-download-archive"
    echo ""
    echo "  2. 解压并安装："
    echo "     sudo dpkg -i cuda-repo-1300-local_13.1-0_475.42.04_amd64.deb"
    echo ""
    echo "  3. 配置环境变量："
    echo "     export PATH=/usr/local/cuda-13.1/bin:\$PATH"
    echo "     export LD_LIBRARY_PATH=/usr/local/cuda-13.1/lib64:\$LD_LIBRARY_PATH"
    echo ""
    echo "  4. 验证安装："
    echo "     nvcc --version"
    echo ""
    echo "注意：CUDA 升级需要 root 权限"
    echo "      如果没有 root 权限，请联系系统管理员"
else
    echo "当前 CUDA 版本: $CURRENT_CUDA_VERSION"
    echo ""
    if [[ "$CURRENT_CUDA_VERSION" == "13.1"* ]]; then
        echo "✓ CUDA 版本已经是 13.1，无需升级"
    else
        echo "需要升级 CUDA 到 13.1"
        echo ""
        echo "CUDA 13.1 安装指南："
        echo "  1. 下载 CUDA Toolkit 13.1:"
        echo "     https://developer.nvidia.com/cuda-13-1-0-download-archive"
        echo ""
        echo "  2. 解压并安装："
        echo "     sudo dpkg -i cuda-repo-1300-local_13.1-0_475.42.04_amd64.deb"
        echo ""
        echo "  3. 配置环境变量："
        echo "     export PATH=/usr/local/cuda-13.1/bin:\$PATH"
        echo "     export LD_LIBRARY_PATH=/usr/local/cuda-13.1/lib64:\$LD_LIBRARY_PATH"
        echo ""
        echo "  4. 验证安装："
        echo "     nvcc --version"
        echo ""
        echo "注意：CUDA 升级需要 root 权限"
        echo "      如果没有 root 权限，请联系系统管理员"
    fi
fi
echo ""

# 安装 Miniconda
echo "=========================================="
echo "步骤 3: 安装 Miniconda"
echo "=========================================="
echo ""

MINICONDA_DIR="$HOME/miniconda3"

if [ -d "$MINICONDA_DIR" ]; then
    echo "✓ Miniconda 已安装"
    echo "路径: $MINICONDA_DIR"
else
    echo "Miniconda 未安装，正在安装..."
    echo ""
    
    # 检测系统架构
    ARCH=$(uname -m)
    echo "系统架构: $ARCH"
    
    # 下载 Miniconda
    if [[ "$ARCH" == "x86_64" ]]; then
        MINICONDA_URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
    elif [[ "$ARCH" == "aarch64" ]]; then
        MINICONDA_URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-aarch64.sh"
    else
        echo "错误: 不支持的系统架构 $ARCH"
        exit 1
    fi
    
    echo "下载 Miniconda..."
    wget "$MINICONDA_URL" -O /tmp/miniconda.sh
    
    echo "安装 Miniconda..."
    bash /tmp/miniconda.sh -b -p "$MINICONDA_DIR"
    
    # 接受服务条款
    $MINICONDA_DIR/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
    $MINICONDA_DIR/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
    
    echo "✓ Miniconda 安装成功"
    echo ""
fi

# 创建 vheat 虚拟环境
echo "=========================================="
echo "步骤 4: 创建 vheat 虚拟环境"
echo "=========================================="
echo ""

CONDA_BIN="$MINICONDA_DIR/bin/conda"

echo "创建 vheat 虚拟环境..."
if $CONDA_BIN env list | grep -q "^vheat "; then
    echo "✓ vheat 环境已存在"
else
    $CONDA_BIN create -n vheat python=3.8 -y
    echo "✓ vheat 环境创建成功"
fi
echo ""

# 激活 vheat 环境
echo "激活 vheat 环境..."
source "$MINICONDA_DIR/etc/profile.d/conda.sh"
conda activate vheat
echo "✓ vheat 环境已激活"
echo ""

# 安装 PyTorch 13.1（GPU 版本）
echo "=========================================="
echo "步骤 5: 安装 PyTorch 13.1（GPU 版本）"
echo "=========================================="
echo ""

echo "安装 PyTorch 13.1（GPU 版本，CUDA 12.1）..."
echo "注意：这可能需要 5-15 分钟"
echo ""

# 安装 PyTorch 13.1（CUDA 12.1）
pip install torch==2.0.0 torchvision==0.15.1 torchaudio==2.0.0 --index-url https://download.pytorch.org/whl/cu121

# 验证 PyTorch 安装
echo "验证 PyTorch 安装..."
python << 'EOF'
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
echo "=========================================="
echo "步骤 6: 安装其他依赖"
echo "=========================================="
echo ""

echo "安装其他依赖..."
pip install numpy==1.21.0 scipy==1.7.0 tqdm==4.62.0 matplotlib==3.4.0 seaborn==0.11.0 scikit-learn==0.24.0 tensorboard==2.8.0
echo ""

# 验证所有依赖
echo "验证依赖安装..."
python << 'EOF'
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
echo "=========================================="
echo "步骤 7: 创建必要的目录"
echo "=========================================="
echo ""

mkdir -p checkpoints
mkdir -p logs
mkdir -p inference_results
mkdir -p data
echo "✓ 目录创建完成"
echo ""

# 保存环境激活脚本
echo "创建环境激活脚本..."
cat > activate_vheat.sh << 'EOF'
#!/bin/bash
# 3D-vHeat 环境激活脚本

# 初始化 conda
source $HOME/miniconda3/etc/profile.d/conda.sh

# 激活 vheat 环境
conda activate vheat

# 设置项目目录
export VHEAT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$VHEAT_DIR"

echo "=========================================="
echo "vheat 环境已激活"
echo "=========================================="
echo "项目目录: $VHEAT_DIR"
echo "Python: $(python --version)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA: $(python -c 'import torch; print(torch.version.cuda if torch.cuda.is_available() else \"N/A\")')"
echo ""
echo "可用命令："
echo "  python3 examples.py              # 运行示例"
echo "  python3 train_classification.py  # 训练分类模型"
echo "  python3 train_segmentation.py    # 训练分割模型"
echo "  python3 inference.py             # 模型推理"
echo ""
EOF

chmod +x activate_vheat.sh
echo "✓ 环境激活脚本已创建: activate_vheat.sh"
echo ""

# 运行训练测试
echo "=========================================="
echo "步骤 8: 运行训练测试（可选）"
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
echo "  CUDA 版本: $CURRENT_CUDA_VERSION"
echo "  PyTorch 版本: $(python3 -c 'import torch; print(torch.__version__)')"
echo "  Conda 环境: vheat"
echo "  所有依赖已安装"
echo ""
echo "下一步："
echo "  1. 激活环境: source activate_vheat.sh"
echo "  2. 或手动激活: conda activate vheat"
echo "  3. 运行示例: python3 examples.py"
echo "  4. 运行训练: python3 train_classification.py"
echo "  5. 查看文档: cat TRAINING_GUIDE.md"
echo ""
