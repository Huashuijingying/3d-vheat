#!/usr/bin/env python3
"""ShapeNetPart 分割训练脚本（线 B）。

复用 train_fields_scaled.py 的训练骨架（AdamW + cosine + AMP + clip1.0），
训练协议对齐 e7：32³ / gaussian / σ=0.05 / small 骨干 / bs8 / seed 可配；
训练 batch == 评估 batch。换用分割头（vheat3d.segmentation.head）与
逐点加权交叉熵（vheat3d.segmentation.loss），每 epoch 在测试集上评估
instance mIoU（ShapeNetPart 官方口径：逐形状对其出现的部件类求 IoU 再平均）
与 class mIoU（逐部件类跨形状累加 intersection/union 后对类平均）。

数据走 data/shapenetpart.py 的缓存 npy：
  data/shapenetpart_train_points.npy (14007, 2048, 3) float32
  data/shapenetpart_train_labels.npy (14007, 2048)    int64
  data/shapenetpart_test_points.npy  (2874, 2048, 3)  float32
  data/shapenetpart_test_labels.npy  (2874, 2048)     int64

用法：
  env -u PYTHONPATH python train_shapenetpart.py --epochs 100 --seed 0
  # 冒烟：200 训练样本 1 epoch
  env -u PYTHONPATH python train_shapenetpart.py --train_limit 200 --epochs 1 --seed 0
"""

import os, sys, time, argparse, random
import numpy as np
import torch
from torch.amp import autocast
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.shapenetpart import load_cached
from vheat3d.segmentation import (
    SegmentationLoss,
    VHeat3DSegmentation,
    VHeat3DSegmentationV2,
    boundary_flags,
    class_frequencies,
    inverse_frequency_weights,
    pointwise_weighted_ce,
)

BACKBONE_CONFIGS = {
    'tiny': {'depths': [2, 2, 2, 2], 'dims': [32, 64, 128, 256]},
    'small': {'depths': [2, 2, 6, 2], 'dims': [64, 128, 256, 512]},
    'medium': {'depths': [2, 2, 6, 2], 'dims': [96, 192, 384, 768]},
    'large': {'depths': [3, 3, 9, 3], 'dims': [96, 192, 384, 768]},
    'xlarge': {'depths': [3, 4, 12, 3], 'dims': [128, 256, 512, 1024]},
}

DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


def apply_seed(seed: int) -> None:
    if seed < 0:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def create_model(voxel_mode='gaussian', sigma=0.05, grid_size=32,
                 backbone='small', post_norm=False, num_parts=50,
                 enable_dynamic_alpha=True, voxel_bounds_mode='batch',
                 head_v2=False, dct_augment=False, dct_augment_skip=()):
    """与 train_fields_scaled.create_model 的骨干构造保持一致，换分割头。

    head_v2=True 时换用 VHeat3DSegmentationV2（v1 体素分支 + 逐点细化残差，
    追加不替换；新增细化分支参数约 3 万 <3M）。
    """
    cfg = BACKBONE_CONFIGS[backbone]
    dims = cfg['dims']
    head_cls = VHeat3DSegmentationV2 if head_v2 else VHeat3DSegmentation
    return head_cls(
        num_parts=num_parts,
        stage_channels=(dims[1], dims[2], dims[3]),  # stage2/3/4 通道
        bounds_mode=voxel_bounds_mode,
        backbone_kwargs=dict(
            depths=cfg['depths'], dims=dims,
            post_norm=post_norm, layer_scale=None, use_bottleneck=False,
            enable_dynamic_alpha=enable_dynamic_alpha, enable_high_freq_boost=False,
            enable_dct_augment=dct_augment, dct_augment_skip=tuple(dct_augment_skip),
            drop_path_rate=0.2, mlp_ratio=4.0, dropout=0.1,
            grid_size=(grid_size, grid_size, grid_size),
            use_checkpoint=False,
            voxel_mode=voxel_mode, voxel_sigma=sigma,
            diffusion='heat', diffusion_steps=1, anisotropic=False,
            decay_sharpness=1.0, input_adaptive_k=False,
            voxel_bounds_mode=voxel_bounds_mode,
        ),
    )


class ShapeNetPartSeg(Dataset):
    """分割数据集：npy 缓存 + 单位球归一化（幂等）。"""

    def __init__(self, points, labels):
        self.pts = np.asarray(points, dtype=np.float32)
        self.lbls = np.asarray(labels, dtype=np.int64)
        assert len(self.pts) == len(self.lbls)

    def __len__(self):
        return len(self.pts)

    def __getitem__(self, idx):
        p = self.pts[idx].copy()
        l = self.lbls[idx]
        centroid = p.mean(0)
        p = p - centroid
        d = np.max(np.sqrt(np.sum(p ** 2, axis=1)))
        if d > 1e-8:
            p = p / d
        return torch.from_numpy(p).float(), torch.from_numpy(l).long()


@torch.no_grad()
def calibrate_bn_stats(model, loader, device, n_batches=100):
    """DCT 增强在 train 期改写特征分布，BN running stats 记录的是增强后分布；
    eval 时增强关闭（DCTAugment 有 training 守卫），分布不匹配会让 eval 崩坏
    （实证：AdaBN 重估 stats 后 inst mIoU 1.7% -> 66%）。评测前做 precise BN：
    reset 全部 BN stats，以累积平均（momentum=None）无增强前向重估。
    必须全程 fp32：增强训练的激活幅度大，fp16 前向溢出会把 NaN 刷进 stats。"""
    from torch.nn.modules.batchnorm import _BatchNorm
    was_training = model.training
    model.eval()
    bns = [m for m in model.modules() if isinstance(m, _BatchNorm)]
    saved_momentum = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
        m.train()
    with torch.no_grad():
        for i, (pts, _) in enumerate(loader):
            if i >= n_batches:
                break
            model(pts.to(device, non_blocking=True))
    for m, mom in zip(bns, saved_momentum):
        m.momentum = mom
    model.train(was_training)


def evaluate_seg(model, loader, device, num_parts, use_amp=False):
    """返回 (instance_miou, class_miou, 点精度)。逐形状混淆矩阵口径。"""
    model.eval()
    inter_cls = torch.zeros(num_parts, device=device)
    union_cls = torch.zeros(num_parts, device=device)
    inst_ious = []
    correct, total = 0, 0
    for pts, lbls in loader:
        pts = pts.to(device, non_blocking=True)
        lbls = lbls.to(device, non_blocking=True)
        with autocast('cuda', enabled=use_amp):
            pred = model(pts).argmax(-1)  # (B, N)
        correct += (pred == lbls).sum().item()
        total += lbls.numel()
        for b in range(pred.shape[0]):
            p, l = pred[b], lbls[b]
            cm = torch.bincount(
                l * num_parts + p, minlength=num_parts * num_parts
            ).reshape(num_parts, num_parts).float()
            gt_count = cm.sum(1)  # 每个部件类的真值点数
            present = gt_count > 0
            inter = cm.diag()
            union = cm.sum(0) + cm.sum(1) - cm.diag()
            inst_ious.append(
                (inter[present] / union[present].clamp(min=1)).mean().item())
            inter_cls += inter
            union_cls += union
    inst_miou = float(np.mean(inst_ious))
    cls_miou = (inter_cls / union_cls.clamp(min=1))[union_cls > 0].mean().item()
    return inst_miou, cls_miou, 100.0 * correct / total


def build_arg_parser():
    parser = argparse.ArgumentParser(description='ShapeNetPart 分割训练（线 B）')
    parser.add_argument('--voxel_mode', type=str, default='gaussian',
                        choices=['binary', 'gaussian', 'sdf', 'trilinear'])
    parser.add_argument('--sigma', type=float, default=0.05)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1.5e-3)
    parser.add_argument('--weight_decay', type=float, default=0.1)
    parser.add_argument('--batch_size', type=int, default=None,
                        help='默认 None → {16:16, 32:8, 64:4}[grid_size]')
    parser.add_argument('--grid_size', type=int, default=32, choices=[16, 32, 64])
    parser.add_argument('--backbone', type=str, default='small',
                        choices=list(BACKBONE_CONFIGS.keys()))
    parser.add_argument('--post_norm', action='store_true')
    parser.add_argument('--num_parts', type=int, default=50)
    parser.add_argument('--bounds-mode', type=str, default='batch',
                        choices=['batch', 'per_sample'])
    parser.add_argument('--head-v2', action='store_true',
                        help='启用 v2 分割头（v1 体素分支 + 逐点 MLP 细化残差，'
                             '新增参数约 3 万；默认关闭不改默认行为）。'
                             '须配 --no-amp：自定义 Conv3d CUDA 算子 backward 与 fp16 不兼容')
    parser.add_argument('--seed', type=int, default=-1)
    parser.add_argument('--tag', type=str, default='')
    parser.add_argument('--label_smoothing', type=float, default=0.0)
    parser.add_argument('--no-amp', action='store_true',
                        help='禁用 fp16 autocast（自定义 Conv3d CUDA 算子 backward 与 fp16 不兼容，会产生 NaN 梯度）')
    parser.add_argument('--two-stage', type=str, default='', help='加载既有 ckpt 冻结骨干只训 head/refine')
    parser.add_argument('--boundary-lambda', type=float, default=0.0, help='>0 启用边界点 loss 加权')
    parser.add_argument('--dct-augment', action='store_true', help='启用 DCT 域训练增强（零推理成本）')
    parser.add_argument('--dct-augment-skip', nargs='+', default=[], choices=['hf', 'drop', 'jitter', 'band'])
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--train_points', type=str,
                        default=os.path.join(DEFAULT_DATA_DIR, 'shapenetpart_train_points.npy'))
    parser.add_argument('--train_labels', type=str,
                        default=os.path.join(DEFAULT_DATA_DIR, 'shapenetpart_train_labels.npy'))
    parser.add_argument('--test_points', type=str,
                        default=os.path.join(DEFAULT_DATA_DIR, 'shapenetpart_test_points.npy'))
    parser.add_argument('--test_labels', type=str,
                        default=os.path.join(DEFAULT_DATA_DIR, 'shapenetpart_test_labels.npy'))
    parser.add_argument('--train_limit', type=int, default=None,
                        help='截断训练集前 N 个样本（冒烟用）')
    parser.add_argument('--eval_limit', type=int, default=None,
                        help='截断测试集前 N 个样本（冒烟用）')
    parser.add_argument('--ckpt_dir', type=str, default=None)
    return parser


def main():
    args = build_arg_parser().parse_args()
    apply_seed(args.seed)

    if args.batch_size is None:
        args.batch_size = {16: 16, 32: 8, 64: 4}[args.grid_size]

    tag_parts = [args.tag or f'shapenetpart_grid{args.grid_size}_{args.backbone}']
    tag = '_'.join(filter(None, tag_parts))
    ckpt_dir = args.ckpt_dir or f'./checkpoints_{tag}'
    log_file = f'logs_{tag}.txt'
    os.makedirs(ckpt_dir, exist_ok=True)

    device = torch.device('cuda')
    model = create_model(
        voxel_mode=args.voxel_mode, sigma=args.sigma, grid_size=args.grid_size,
        backbone=args.backbone, post_norm=args.post_norm,
        num_parts=args.num_parts, voxel_bounds_mode=args.bounds_mode,
        head_v2=args.head_v2,
        dct_augment=args.dct_augment, dct_augment_skip=args.dct_augment_skip,
    ).to(device)

    if args.two_stage:
        state = torch.load(args.two_stage, map_location='cpu')
        if isinstance(state, dict) and 'model' in state:
            state = state['model']
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f'[two-stage] loaded {args.two_stage}; missing={len(missing)} unexpected={len(unexpected)}')
        for p_ in model.backbone.parameters():
            p_.requires_grad = False
        ntrain = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)
        print(f'[two-stage] backbone frozen; trainable params: {ntrain:,}')
    nparams = sum(p.numel() for p in model.parameters())
    head_params = sum(p.numel() for p in model.head.parameters())
    print(f'Params total: {nparams:,} (head: {head_params:,})', file=sys.stderr)

    train_pts, train_lbls = np.load(args.train_points), np.load(args.train_labels)
    test_pts, test_lbls = np.load(args.test_points), np.load(args.test_labels)
    if args.train_limit:
        train_pts, train_lbls = train_pts[:args.train_limit], train_lbls[:args.train_limit]
    if args.eval_limit:
        test_pts, test_lbls = test_pts[:args.eval_limit], test_lbls[:args.eval_limit]
    print(f'train: {len(train_pts)}  test: {len(test_pts)}  bs: {args.batch_size}',
          file=sys.stderr)

    # 类别频率权重：全训练集统计一次（稳定，不随 batch 波动）
    counts = class_frequencies(train_lbls, args.num_parts)
    class_weights = inverse_frequency_weights(counts)
    print(f'class weights: min={class_weights.min():.3f} max={class_weights.max():.3f}',
          file=sys.stderr)
    criterion = SegmentationLoss(num_parts=args.num_parts,
                                 class_weights=class_weights,
                                 label_smoothing=args.label_smoothing)

    train_ds = ShapeNetPartSeg(train_pts, train_lbls)
    test_ds = ShapeNetPartSeg(test_pts, test_lbls)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True,
                              drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    try:
        scaler = torch.amp.GradScaler('cuda')
    except AttributeError:  # torch < 2.3
        scaler = torch.cuda.amp.GradScaler()

    best_miou = 0.0
    best_epoch = -1
    start = time.time()
    log_lines = []
    torch.cuda.reset_peak_memory_stats()

    for epoch in range(args.epochs):
        model.train()
        train_loss, train_correct, train_total, nb = 0.0, 0, 0, 0
        t0 = time.time()
        for pts, lbls in train_loader:
            pts = pts.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)
            if args.no_amp:
                logits = model(pts)          # (B, N, num_parts)
                if args.boundary_lambda > 0:
                    bflag = boundary_flags(pts, lbls)
                    pt_w = (1.0 + args.boundary_lambda * bflag) * criterion.class_weights.to(lbls.device)[lbls]
                    loss = pointwise_weighted_ce(logits, lbls, criterion.class_weights, pt_w)
                else:
                    loss = criterion(logits, lbls)
            else:
                with autocast('cuda'):
                    logits = model(pts)
                    loss = criterion(logits, lbls)
            if not torch.isfinite(loss):
                print(f'WARNING: non-finite loss at step, skipping batch')
                optimizer.zero_grad(); continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            train_loss += loss.item()
            train_correct += (logits.argmax(-1) == lbls).sum().item()
            train_total += lbls.numel()
            nb += 1
        scheduler.step()
        train_time = time.time() - t0
        train_point_acc = 100.0 * train_correct / max(train_total, 1)

        if args.dct_augment:
            calibrate_bn_stats(model, train_loader, device)
        inst_miou, cls_miou, point_acc = evaluate_seg(
            model, test_loader, device, args.num_parts, use_amp=not args.no_amp)
        epoch_time = time.time() - t0

        peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
        elapsed = time.time() - start
        msg = (f'Epoch {epoch:3d} | loss={train_loss/max(nb,1):.4f} '
               f'train_pt_acc={train_point_acc:.2f}% '
               f'inst_miou={inst_miou*100:.2f}% cls_miou={cls_miou*100:.2f}% '
               f'test_pt_acc={point_acc:.2f}% '
               f'lr={scheduler.get_last_lr()[0]:.2e} '
               f'train={train_time:.0f}s epoch={epoch_time:.0f}s '
               f'peak_mem={peak_mem:.0f}MiB total={elapsed:.0f}s')
        print(msg)
        log_lines.append(msg)

        if inst_miou > best_miou:
            best_miou = inst_miou
            best_epoch = epoch
            torch.save({'model': model.state_dict(), 'epoch': epoch,
                        'instance_miou': inst_miou, 'class_miou': cls_miou,
                        'args': vars(args)},
                       os.path.join(ckpt_dir, 'best_model.pth'))
            print(f'  ★ New best instance mIoU: {best_miou*100:.2f}% at epoch {epoch}')
        torch.save({'model': model.state_dict(), 'epoch': epoch,
                    'instance_miou': inst_miou, 'class_miou': cls_miou,
                    'class_weights': class_weights, 'args': vars(args)},
                   os.path.join(ckpt_dir, 'last_model.pth'))

    total_time = time.time() - start
    peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
    summary = (f'\n===== {tag} =====\n'
               f'Best instance mIoU: {best_miou*100:.2f}% at epoch {best_epoch}\n'
               f'Params: {nparams:,} (head: {head_params:,})\n'
               f'Grid: {args.grid_size}³  voxel: {args.voxel_mode} σ={args.sigma}\n'
               f'Backbone: {args.backbone}  Batch: {args.batch_size}\n'
               f'Peak mem: {peak_mem:.0f}MiB\n'
               f'Time: {total_time:.0f}s ({total_time/max(args.epochs,1):.0f}s/epg avg)\n')
    print(summary)
    log_lines.append(summary)

    with open(log_file, 'w') as f:
        f.write('\n'.join(log_lines))


if __name__ == '__main__':
    main()
