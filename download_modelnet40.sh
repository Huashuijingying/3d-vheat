#!/bin/bash

# ModelNet40数据集下载脚本
# 用于下载和准备ModelNet40数据集

set -e  # 遇到错误立即退出

echo "========================================"
echo "ModelNet40数据集下载脚本"
echo "========================================"

# 数据集根目录
DATA_ROOT="./data/modelnet40"
mkdir -p ${DATA_ROOT}

echo ""
echo "步骤 1: 下载ModelNet40数据集..."
echo "数据集URL: https://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048.zip"

# 检查是否已经下载
if [ -f "${DATA_ROOT}/modelnet40_ply_hdf5_2048.zip" ]; then
    echo "数据集已存在，跳过下载"
else
    echo "正在下载数据集..."
    cd ${DATA_ROOT}
    wget -c https://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048.zip || \
    curl -L -o modelnet40_ply_hdf5_2048.zip https://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048.zip
    cd ../..
fi

echo ""
echo "步骤 2: 解压数据集..."
cd ${DATA_ROOT}

# 检查是否已经解压
if [ -d "modelnet40_ply_hdf5_2048" ]; then
    echo "数据集已解压，跳过解压"
else
    echo "正在解压..."
    unzip -q modelnet40_ply_hdf5_2048.zip
fi

cd ../..

echo ""
echo "步骤 3: 验证数据集结构..."
TRAIN_FILES=$(find ${DATA_ROOT}/modelnet40_ply_hdf5_2048/ply_data_train0.h5 -type f 2>/dev/null | wc -l)
TEST_FILES=$(find ${DATA_ROOT}/modelnet40_ply_hdf5_2048/ply_data_test0.h5 -type f 2>/dev/null | wc -l)

if [ ${TRAIN_FILES} -gt 0 ] && [ ${TEST_FILES} -gt 0 ]; then
    echo "✓ 数据集验证成功"
    echo "  - 训练文件: ${TRAIN_FILES}"
    echo "  - 测试文件: ${TEST_FILES}"
else
    echo "✗ 数据集验证失败"
    exit 1
fi

echo ""
echo "步骤 4: 创建数据集信息文件..."
cat > ${DATA_ROOT}/dataset_info.txt << EOF
ModelNet40数据集信息
===================
下载日期: $(date)
数据格式: HDF5 (PLY点云)
点云数量: 2048点/样本
类别数量: 40
训练样本: 9843
测试样本: 2468
数据路径: ${DATA_ROOT}/modelnet40_ply_hdf5_2048
EOF

echo "========================================"
echo "ModelNet40数据集准备完成！"
echo "========================================"
echo ""
echo "数据集位置: ${DATA_ROOT}/modelnet40_ply_hdf5_2048"
echo ""
echo "下一步：运行训练脚本"
echo "  python train_classification.py --dataset modelnet40 --data_root ${DATA_ROOT}"
echo ""
