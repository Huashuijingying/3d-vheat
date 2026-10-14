# 数据集说明

所有数据文件不进仓库（体积与许可原因），由脚本下载/生成到 `data/`。三个任务的契约如下。

## 1. ScanObjectNN（分类，真实扫描）

- 变体：**PB_T50_RS**（最难官方变体），官方完整 h5
- 契约：train 11,416 / test 2,882 / **15 类（标签 0–14）** / 1024 点
- 仓库内文件：`data/scanobjectnn_{train,test}_{points,labels}.npy`（由 h5 转换，对齐 ModelNet40 npy 通道序）
- 下载：`bash ops/download_data.sh`（hf-mirror 镜像 `cminst/ScanObjectNN`，官方完整 h5；勿用 2019 旧版镜像——2,309 样本旧子集）

## 2. ShapeNetPart（分割）+ ShapeNet-C（分割侧损坏基准）

- 契约：官方 part_annotation 子集，**50 类部件**；评估双口径（instance mIoU 主口径 + class mIoU 并集口径）
- 下载：hf-mirror 镜像 `cminst/ShapeNet` 的 `shapenetcore_partanno_segmentation_benchmark_v0_normal.zip`（带法线版，只用 xyz）
- **ShapeNet-C 为自生成**：官方分割侧无现成损坏版，用 PointCloud-C 官方损坏代码处理 ShapeNetPart val（7 损坏 × 5 强度），生成脚本 `experiments/gen_shapenetc.py`；指标 = 原始 mIoU 全表 + **RmCE**（官方指标），mCE 近似值仅辅助（近似口径已在 json 字段注明）

## 3. ModelNet40-33（分类，合成基准）

- 33 类子集（诚实标注版）：train 7,589 / test 1,860 / 1024 点
- **标签保持原 ModelNet40 的 0–39 刻度**（33 个唯一值），分类头 num_classes=40
- 预计算 npy：`data/modelnet40_{train,test}_{points,labels}.npy`（由 OFF 表面采样，见 `download_modelnet40.sh` / `data/convert_modelnet40.py`）
- 官方 ModelNet-C 全量损坏基准（15 损坏 × 4 强度）评估进行中：损坏管线用官方（ldkong1205/PointCloud-C），样本按 33 类子集过滤并声明

## 协议声明（重要）

- **训练 batch = 评估 batch = 8**：体素化 bounds 统计量随 batch 变化（实测 batch 效应可达 12pp），评估协议是结果的一部分，换协议必须重测并声明
- 增强臂（DCTAug 系）评测与 BN 校准全程 **fp32**（fp16 下大幅度激活会污染 BN running stats，实测干净 1.7% 的假象）
- 数据泄露自查已做：train/test 物理分离 + 逐样本 MD5 查重（0 重叠）+ 逐样本独立归一化
