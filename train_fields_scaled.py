import os, sys, time, argparse, random
import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast
from experiments.pointcutmix import pointcutmix_random
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiments.ema import ModelEma
from experiments.voxnet import VoxelCNN
from vheat3d.modules.vheat3d_migrated import VHeat3DMigrated

BACKBONE_CONFIGS = {
    'tiny': {'depths': [2, 2, 2, 2], 'dims': [32, 64, 128, 256]},
    'small': {'depths': [2, 2, 6, 2], 'dims': [64, 128, 256, 512]},
    'medium': {'depths': [2, 2, 6, 2], 'dims': [96, 192, 384, 768]},
    'large': {'depths': [3, 3, 9, 3], 'dims': [96, 192, 384, 768]},
    'xlarge': {'depths': [3, 4, 12, 3], 'dims': [128, 256, 512, 1024]},
}


def apply_seed(seed: int) -> None:
    if seed < 0:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _kd_loss(s_logits, t_logits, temp=4.0):
    """KL 蒸馏（软目标，温度 T，x T^2 梯度尺度还原）。"""
    import torch.nn.functional as F
    T = float(temp)
    log_p = F.log_softmax(s_logits / T, dim=1)
    q = F.softmax(t_logits / T, dim=1)
    return F.kl_div(log_p, q, reduction='batchmean') * (T * T)


def _get_dct_aug_module(model):
    """定位模型内的 DCTAugment 模块（兼容骨干直出/包装两种结构）。"""
    m = model
    if hasattr(m, 'backbone'):
        m = getattr(m, 'backbone')
    return getattr(m, 'dct_augment', None)


def calibrate_bn_stats(model, loader, device, n_batches=100):
    """DCT 增强在 train 期改写特征分布，BN running stats 记录的是增强后分布；
    eval 时增强关闭（DCTAugment 有 training 守卫），分布不匹配会让 eval 崩坏
    （分割臂实证：AdaBN 重估 stats 后 inst mIoU 1.7% -> 66%）。评测前做
    precise BN：reset 全部 BN stats，以累积平均（momentum=None）无增强前向
    重估。必须全程 fp32，防止大幅度激活在 fp16 下溢出污染 stats。"""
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


def create_model(model_arch='vheat', voxel_mode='gaussian', sigma=0.05, grid_size=32,
                 backbone='small', post_norm=False,
                 diffusion='heat', diffusion_steps=1, anisotropic=False,
                 decay_sharpness=1.0, enable_dynamic_alpha=True,
                 voxel_bounds_mode='batch', dct_augment=False, dct_augment_skip=(),
                 input_adaptive_k=False, num_classes=40):
    if model_arch == 'voxnet':
        # 跨骨干臂：同一条 σ体素化 + DCTAugment 输入管线，普通 3D CNN 骨干
        return VoxelCNN(
            num_classes=num_classes, grid_size=grid_size,
            voxel_mode=voxel_mode, voxel_sigma=sigma,
            voxel_bounds_mode=voxel_bounds_mode,
            enable_dct_augment=dct_augment,
            dct_augment_skip=list(dct_augment_skip),
        )
    cfg = BACKBONE_CONFIGS[backbone]
    return VHeat3DMigrated(
        num_classes=num_classes,
        depths=cfg['depths'], dims=cfg['dims'],
        post_norm=post_norm, layer_scale=None, use_bottleneck=False,
        enable_dynamic_alpha=enable_dynamic_alpha, enable_high_freq_boost=False,
        drop_path_rate=0.2, mlp_ratio=4.0, dropout=0.1,
        grid_size=(grid_size, grid_size, grid_size),
        use_checkpoint=False, enable_dct_augment=dct_augment,
        dct_augment_skip=tuple(dct_augment_skip),
        voxel_mode=voxel_mode, voxel_sigma=sigma,
        diffusion=diffusion, diffusion_steps=diffusion_steps, anisotropic=anisotropic,
        decay_sharpness=decay_sharpness,
        input_adaptive_k=input_adaptive_k,
        voxel_bounds_mode=voxel_bounds_mode,
    )

class MN40(Dataset):
    def __init__(self, pts, lbls, rrs_augment: bool = False, seed: int = 0):
        self.pts = np.load(pts).astype(np.float32)
        self.lbls = np.load(lbls).astype(np.int64)
        self.rrs = rrs_augment
        self.gen = np.random.RandomState(seed)
    def __len__(self):
        return len(self.pts)
    def __getitem__(self, idx):
        p = self.pts[idx].copy()
        l = self.lbls[idx]
        centroid = p.mean(0)
        p = p - centroid
        d = np.max(np.sqrt(np.sum(p ** 2, axis=1)))
        if d > 1e-8: p = p / d
        if self.rrs:
            theta = self.gen.uniform(0, 2 * np.pi)
            rot = np.array([[np.cos(theta), -np.sin(theta), 0],
                            [np.sin(theta),  np.cos(theta), 0],
                            [0, 0, 1]], dtype=np.float32)
            p = p @ rot.T
            p = p * self.gen.uniform(0.8, 1.25)
        return torch.from_numpy(p).float(), torch.tensor(l).long()

def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='vheat', choices=['vheat', 'voxnet'],
                        help='骨干族：vheat=热扩散骨干（默认）；voxnet=同体素管线的普通 3D CNN（跨骨干验证）')
    parser.add_argument('--voxel_mode', type=str, default='gaussian', choices=['binary', 'gaussian', 'sdf', 'trilinear'])
    parser.add_argument('--sigma', type=float, default=0.05)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1.5e-3)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--grid_size', type=int, default=32, choices=[16, 32, 64])
    parser.add_argument('--backbone', type=str, default='small', choices=list(BACKBONE_CONFIGS.keys()))
    parser.add_argument('--post_norm', action='store_true')
    parser.add_argument('--init-from', type=str, default=None,
                        help='从指定 ckpt 初始化权重（Clean Polish 用）')
    parser.add_argument('--cutmix', action='store_true',
                        help='启用 PointCutMix-R 随机替换增强（对照臂）')
    parser.add_argument('--cutmix-alpha', type=float, default=1.0)
    parser.add_argument('--kd-teacher', type=str, default=None,
                        help='冻结老师 ckpt（双视角蒸馏：干净视角 KL）')
    parser.add_argument('--kd-alpha', type=float, default=1.0)
    parser.add_argument('--kd-temp', type=float, default=4.0)
    parser.add_argument('--no-amp', action='store_true',
                        help='fp32 前向（RRS/增强臂 NaN 修复，与分割臂同款）')
    parser.add_argument('--tag', type=str, default='')
    parser.add_argument('--diffusion', type=str, default='heat',
                        choices=['heat', 'none', 'ideal', 'cosine', 'fixed_heat'])
    parser.add_argument('--diffusion-steps', type=int, default=1)
    parser.add_argument('--anisotropic', action='store_true')
    parser.add_argument('--freeze-decay-temp', action='store_true')
    parser.add_argument('--static-alpha', action='store_true')
    parser.add_argument('--tau-invert', action='store_true')
    parser.add_argument('--diffusion-sharpness', type=float, default=1.0)
    parser.add_argument('--bounds-mode', type=str, default='batch',
                        choices=['batch', 'per_sample'])
    parser.add_argument('--seed', type=int, default=-1,
                        help='RNG seed for random/numpy/torch/cuda; -1 disables seeding')
    parser.add_argument('--dct-augment', action='store_true',
                        help='enable DCT-domain training augmentation')
    parser.add_argument('--rrs-augment', action='store_true', help='训练期随机旋转+缩放（RRS）增强')
    parser.add_argument('--dct-augment-skip', nargs='+', default=[],
                        choices=['hf', 'drop', 'jitter', 'band'],
                        help='disable DCTAugment components (leave-one-out ablation)')
    parser.add_argument('--input-adaptive-k', action='store_true',
                        help='predict heat diffusivity k from input statistics (beyond 2D vHeat)')
    parser.add_argument('--train_points', type=str, default='./data/modelnet40_train_points.npy',
                        help='训练集点云 npy（默认保持原 ModelNet40 行为）')
    parser.add_argument('--train_labels', type=str, default='./data/modelnet40_train_labels.npy',
                        help='训练集标签 npy')
    parser.add_argument('--test_points', type=str, default='./data/modelnet40_test_points.npy',
                        help='测试集点云 npy')
    parser.add_argument('--test_labels', type=str, default='./data/modelnet40_test_labels.npy',
                        help='测试集标签 npy')
    parser.add_argument('--num_classes', type=int, default=40,
                        help='分类头类别数（默认 40=ModelNet40；ScanObjectNN 用 15）')
    parser.add_argument('--train_limit', type=int, default=None,
                        help='截断训练集前 N 个样本（冒烟用）')
    parser.add_argument('--eval_limit', type=int, default=None,
                        help='截断测试集前 N 个样本（冒烟用）')
    parser.add_argument('--ema', action='store_true',
                        help='维护一份权重 EMA 副本，验证/保存 best 用 EMA 权重（默认关闭）')
    parser.add_argument('--ema-decay', type=float, default=0.999,
                        help='EMA 衰减系数 d ∈ (0,1)，仅 --ema 时生效')
    return parser


def model_kwargs_from_args(args) -> dict:
    return {
        'model_arch': getattr(args, 'model', 'vheat'),
        'voxel_mode': args.voxel_mode,
        'sigma': args.sigma,
        'grid_size': args.grid_size,
        'backbone': args.backbone,
        'post_norm': args.post_norm,
        'diffusion': args.diffusion,
        'diffusion_steps': args.diffusion_steps,
        'anisotropic': args.anisotropic,
        'decay_sharpness': args.diffusion_sharpness,
        'enable_dynamic_alpha': not args.static_alpha,
        'voxel_bounds_mode': args.bounds_mode,
        'dct_augment': args.dct_augment,
        'dct_augment_skip': list(getattr(args, 'dct_augment_skip', [])),
        'input_adaptive_k': bool(getattr(args, 'input_adaptive_k', False)),
        'num_classes': getattr(args, 'num_classes', 40),
    }


def main():
    args = build_arg_parser().parse_args()
    apply_seed(args.seed)

    if args.batch_size is None:
        args.batch_size = {16: 16, 32: 8, 64: 4}[args.grid_size]

    voxel_size = 0.1 * (32 / args.grid_size)

    tag_parts = [args.tag or f'grid{args.grid_size}_{args.backbone}']
    tag = '_'.join(filter(None, tag_parts))
    ckpt_dir = f'./checkpoints_{tag}'
    log_file = f'logs_{tag}.txt'
    os.makedirs(ckpt_dir, exist_ok=True)

    model = create_model(**model_kwargs_from_args(args)).cuda()
    if args.init_from:
        sd = torch.load(args.init_from, map_location='cpu')
        if isinstance(sd, dict) and 'model' in sd and hasattr(sd['model'], 'keys'):
            sd = sd['model']
        model.load_state_dict(sd)
        print(f'init-from loaded: {args.init_from}', file=sys.stderr)

    teacher_model = None
    if args.kd_teacher:
        teacher_model = create_model(**model_kwargs_from_args(args)).cuda()
        tsd = torch.load(args.kd_teacher, map_location='cpu')
        if isinstance(tsd, dict) and 'model' in tsd and hasattr(tsd['model'], 'keys'):
            tsd = tsd['model']
        missing, unexpected = teacher_model.load_state_dict(tsd, strict=False)
        real_missing = [k for k in missing if 'dct_augment' not in k]
        assert not real_missing, f'KD teacher load missing keys: {real_missing[:5]}'
        teacher_model.eval()
        for p_ in teacher_model.parameters():
            p_.requires_grad_(False)
        print(f'KD teacher loaded: {args.kd_teacher} '
              f'(skipped {len(missing)} dct_augment keys)', file=sys.stderr)
    nparams = sum(p.numel() for p in model.parameters())
    print(f'Params: {nparams:,}', file=sys.stderr)

    if args.freeze_decay_temp:
        for m in model.modules():
            if hasattr(m, 'decay_temp'):
                m.decay_temp.requires_grad_(False)
    if args.tau_invert:
        blocks = [m for m in model.modules() if hasattr(m, 'decay_temp')]
        with torch.no_grad():
            for i, m in enumerate(blocks):
                m.decay_temp.fill_(0.5 + 1.5 * i / max(len(blocks) - 1, 1))

    train_ds = MN40(args.train_points, args.train_labels, rrs_augment=args.rrs_augment, seed=args.seed if args.seed >= 0 else 0)
    test_ds = MN40(args.test_points, args.test_labels)
    if args.train_limit:
        train_ds = Subset(train_ds, range(min(args.train_limit, len(train_ds))))
    if args.eval_limit:
        test_ds = Subset(test_ds, range(min(args.eval_limit, len(test_ds))))
    print(f'train: {len(train_ds)}  test: {len(test_ds)}  bs: {args.batch_size}',
          file=sys.stderr)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    try:
        scaler = torch.amp.GradScaler('cuda', enabled=not args.no_amp)
    except AttributeError:  # torch < 2.3
        scaler = torch.cuda.amp.GradScaler(enabled=not args.no_amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.2)

    ema = ModelEma(model, decay=args.ema_decay) if args.ema else None
    if ema is not None:
        print(f'EMA enabled: decay={args.ema_decay}', file=sys.stderr)

    best_acc = 0.0
    best_acc_ema = -1.0  # 从 -1 起步，保证首个 epoch（即使 EMA acc=0）也会落盘
    best_epoch = -1
    start = time.time()
    log_lines = []

    for epoch in range(args.epochs):
        model.train()
        train_correct, train_total, train_loss = 0, 0, 0.0
        for pts, lbls in tqdm(train_loader, desc=f'Epoch {epoch}'):
            pts = pts.cuda(non_blocking=True)
            lbls = lbls.cuda(non_blocking=True)
            if args.cutmix and np.random.random() < 0.5:
                mixed, lam, y_a, y_b = pointcutmix_random(
                    pts, lbls, args.num_classes, args.cutmix_alpha)
                with autocast('cuda', enabled=not args.no_amp):
                    out = model(mixed)
                loss = lam * criterion(out, y_a) + (1.0 - lam) * criterion(out, y_b)
            else:
                with autocast('cuda', enabled=not args.no_amp):
                    out = model(pts)
                    loss = criterion(out, lbls)
            if teacher_model is not None:
                _aug = _get_dct_aug_module(model)
                _restore = False
                if _aug is not None and getattr(_aug, 'training', False):
                    _restore = True
                    _aug.eval()
                with torch.no_grad():
                    if args.no_amp:
                        t_out = teacher_model(pts)
                    else:
                        with autocast('cuda'):
                            t_out = teacher_model(pts)
                if args.no_amp:
                    s_out = model(pts)
                else:
                    with autocast('cuda'):
                        s_out = model(pts)
                if _restore:
                    _aug.train()
                loss = loss + args.kd_alpha * _kd_loss(s_out, t_out, args.kd_temp)
            if not torch.isfinite(loss):
                print('WARNING: non-finite loss, skipping batch', file=sys.stderr)
                optimizer.zero_grad()
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if ema is not None:
                ema.update(model)
            train_loss += loss.item()
            _, pred = out.max(1)
            train_total += lbls.size(0)
            train_correct += pred.eq(lbls).sum().item()
        scheduler.step()
        train_acc = 100.0 * train_correct / train_total

        if args.dct_augment:
            calibrate_bn_stats(model, train_loader, 'cuda')
            if ema is not None:
                calibrate_bn_stats(ema.module, train_loader, 'cuda')
        model.eval()
        test_correct, test_total = 0, 0
        with torch.no_grad():
            for pts, lbls in test_loader:
                pts = pts.cuda(non_blocking=True)
                lbls = lbls.cuda(non_blocking=True)
                with autocast('cuda', enabled=not args.no_amp):
                    out = model(pts)
                _, pred = out.max(1)
                test_total += lbls.size(0)
                test_correct += pred.eq(lbls).sum().item()
        test_acc = 100.0 * test_correct / test_total

        test_acc_ema = None
        if ema is not None:
            ema_correct, ema_total = 0, 0
            with torch.no_grad():
                for pts, lbls in test_loader:
                    pts = pts.cuda(non_blocking=True)
                    lbls = lbls.cuda(non_blocking=True)
                    with autocast('cuda', enabled=not args.no_amp):
                        out_e = ema.module(pts)
                    _, pred_e = out_e.max(1)
                    ema_total += lbls.size(0)
                    ema_correct += pred_e.eq(lbls).sum().item()
            test_acc_ema = 100.0 * ema_correct / ema_total

        elapsed = time.time() - start
        msg = (f'Epoch {epoch:3d} | train_loss={train_loss/len(train_loader):.4f} '
               f'train_acc={train_acc:.2f}% test_acc={test_acc:.2f}% '
               f'lr={scheduler.get_last_lr()[0]:.2e} time={elapsed:.0f}s')
        if test_acc_ema is not None:
            msg += f' test_acc_ema={test_acc_ema:.2f}%'
        print(msg)
        log_lines.append(msg)

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch
            torch.save(model.state_dict(), f'{ckpt_dir}/best_model.pth')
            print(f'  ★ New best: {best_acc:.2f}% at epoch {epoch}')
        if test_acc_ema is not None and test_acc_ema > best_acc_ema:
            best_acc_ema = test_acc_ema
            torch.save(ema.module.state_dict(), f'{ckpt_dir}/best_model_ema.pth')
            print(f'  ★ New EMA best: {best_acc_ema:.2f}% at epoch {epoch}')

    total_time = time.time() - start
    summary = (f'\n===== {tag} =====\n'
               f'Best: {best_acc:.2f}% at epoch {best_epoch}\n'
               f'Params: {nparams:,}\n'
               f'Grid: {args.grid_size}³\n'
               f'Backbone: {args.backbone}\n'
               f'Batch: {args.batch_size}\n'
               f'Time: {total_time:.0f}s\n')
    if args.ema:
        summary += f'Best EMA: {best_acc_ema:.2f}% (decay={args.ema_decay})\n'
    print(summary)
    log_lines.append(summary)

    with open(log_file, 'w') as f:
        f.write('\n'.join(log_lines))

if __name__ == '__main__':
    main()
