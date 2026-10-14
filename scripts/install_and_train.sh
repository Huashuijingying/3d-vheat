#!/bin/bash

# 3D-vHeat 快速安装和训练脚本
# 安装 PyTorch（GPU 版本），编译 CUDA 扩展，运行训练

set -e  # 遇到错误立即退出

echo "=========================================="
echo "3D-vHeat 快速安装和训练"
echo "=========================================="
echo ""

# 激活 vheat 环境
echo "激活 vheat 环境..."
source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate vheat
echo "✓ vheat 环境已激活"
echo ""

# 步骤 1: 安装 PyTorch（GPU 版本）
echo "=========================================="
echo "步骤 1: 安装 PyTorch（GPU 版本）"
echo "=========================================="
echo ""

echo "安装 PyTorch 2.4.0（GPU 版本，CUDA 12.1）..."
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121
echo ""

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

# 步骤 2: 安装其他依赖
echo "=========================================="
echo "步骤 2: 安装其他依赖"
echo "=========================================="
echo ""

echo "安装其他依赖..."
pip install numpy scipy tqdm matplotlib seaborn scikit-learn tensorboard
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

# 步骤 3: 创建必要的目录
echo "=========================================="
echo "步骤 3: 创建必要的目录"
echo "=========================================="
echo ""

mkdir -p checkpoints
mkdir -p logs
mkdir -p inference_results
mkdir -p data
echo "✓ 目录创建完成"
echo ""

# 步骤 4: 编译 CUDA 扩展
echo "=========================================="
echo "步骤 4: 编译 CUDA 扩展"
echo "=========================================="
echo ""

echo "是否编译 CUDA Tiles 扩展？"
echo "这将编译真正的 CUDA C++ kernel，包括："
echo "  - 3D DCT/IDCT CUDA kernels"
echo "  - Tile 化 3D 卷积 CUDA kernels"
echo ""
echo "注意："
echo "  - 需要 CUDA Toolkit 13.1（已安装）"
echo "  - 需要 PyTorch 2.4.0（已安装）"
echo "  - 编译时间：5-10 分钟"
echo "  - 磁盘占用：~500 MB"
echo ""
read -p "是否继续？(y/n): " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "开始编译 CUDA 扩展..."
    echo ""
    
    # 编译 CUDA 扩展
    python setup_cuda.py build_ext --inplace
    
    if [ $? -eq 0 ]; then
        echo ""
        echo "✓ CUDA 扩展编译成功！"
        echo ""
        
        # 测试导入
        echo "测试 CUDA 扩展..."
        python -c "import vheat3d_cuda; print('CUDA 扩展导入成功')"
        
        if [ $? -eq 0 ]; then
            echo "✓ CUDA 扩展测试通过！"
        else
            echo "✗ CUDA 扩展测试失败"
        fi
    else
        echo ""
        echo "✗ CUDA 扩展编译失败"
        echo "将使用 Python 分块版本"
    fi
else
    echo "跳过 CUDA 扩展编译"
    echo "将使用 Python 分块版本"
fi
echo ""

# 步骤 5: 测试代码
echo "=========================================="
echo "步骤 5: 测试代码"
echo "=========================================="
echo ""

echo "测试 3D-vHeat 导入..."
python << 'EOF'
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

# 步骤 6: 运行训练测试
echo "=========================================="
echo "步骤 6: 运行训练测试"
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
    
    python train_classification.py \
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
echo "安装和训练完成！"
echo "=========================================="
echo ""
echo "环境信息："
echo "  CUDA 版本: $(nvcc --version | grep 'release' | sed 's/.*release //' | sed 's/,.*//')"
echo "  PyTorch 版本: $(python -c 'import torch; print(torch.__version__)')"
echo "  Conda 环境: vheat"
echo ""
echo "下一步："
echo "  1. 运行示例: python3 examples.py"
echo "  2. 运行训练: python3 train_classification.py"
echo "  3. 运行推理: python3 inference.py"
echo "  4. 查看文档: cat TRAINING_GUIDE.md"
echo ""
