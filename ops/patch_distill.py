"""train_fields_scaled.py 双视角蒸馏补丁：
--kd-teacher（冻结老师）+ --kd-alpha/--kd-temp + 训练循环加"干净视角 KL 蒸馏"项。
增强视角 = 主分支（dct_augment 模块在 train 模式下照常增强，鲁棒来源不动）；
干净视角 = 临时把 dct_augment 切 eval（training 守卫直接返回原输入）后学生/老师
第二次前向，学生向老师做 KD（CE 保鲁棒 + KL 拉 clean，两者输入不同、梯度不抢）。
"""
p = '/srv/3dvheat-ext/train_fields_scaled.py'
src = open(p).read()
assert '--kd-teacher' not in src, 'already patched'

# 1) argparse（挂在 cutmix-alpha 旁）
a = "    parser.add_argument('--cutmix-alpha', type=float, default=1.0)\n"
assert a in src, 'argparse anchor missing'
src = src.replace(a, a +
    "    parser.add_argument('--kd-teacher', type=str, default=None,\n"
    "                        help='冻结老师 ckpt（双视角蒸馏：干净视角 KL）')\n"
    "    parser.add_argument('--kd-alpha', type=float, default=1.0)\n"
    "    parser.add_argument('--kd-temp', type=float, default=4.0)\n", 1)

# 2) KD 损失函数（模块级，插在 calibrate_bn_stats 定义之前）
anchor_fn = 'def calibrate_bn_stats('
assert anchor_fn in src
kd_fn = '''def _kd_loss(s_logits, t_logits, temp=4.0):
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


''' + anchor_fn
src = src.replace(anchor_fn, kd_fn, 1)

# 3) teacher 构建（插在 init-from 块之后）
a2 = """        model.load_state_dict(sd)
        print(f'init-from loaded: {args.init_from}', file=sys.stderr)"""
assert a2 in src, 'init-from anchor missing'
src = src.replace(a2, a2 + """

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
              f'(skipped {len(missing)} dct_augment keys)', file=sys.stderr)""", 1)

# 4) 训练循环：非有限检查之前插蒸馏项
a3 = """            if not torch.isfinite(loss):
                print('WARNING: non-finite loss, skipping batch', file=sys.stderr)"""
assert a3 in src, 'train loop anchor missing'
src = src.replace(a3, """            if teacher_model is not None:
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
""" + a3, 1)

open(p, 'w').write(src)
print('distill patch ok')
