"""M_total(ω) 频域响应实证（Method 复合公式验证，2026-10-14）。

论文口径：复合低通 M_total(ω) ≈ exp(−(σ²/2 + k·τ)‖ω‖²)。本脚本在训好的
vHeat 骨干（learned τ，eval 模式）上用真实测试批的逐 bin 功率谱之比作经验
传递函数，全部测量在 32³ 同分辨率上闭合：

  A(r,σ) = 体素化(σ) / 近二值参考 的谱比 —— σ 项（splat 低通）
  B(r)   = 同分辨率 HeatBlock3D 组 逐块谱比之积 —— 扩散项（k·τ，行为级实测）
  C(r,σ) = 体素化→最后一个同分辨率热块的整段谱比 —— 复合段实测

检验三件事：
  1) 高斯形：log 响应 vs ‖ω‖²（归一化频率半径平方）的线性度 R²；
  2) σ 项结构：s_in(σ)（A 的拟合斜率）对 σ² 的线性度（exp(−σ²·c) 结构）；
  3) 复合可加性：s_comp(σ) − s_in(σ) ≈ s_heat（跨 σ 稳定）——
     σ 项与扩散项在指数上可分离，即 M_total ≈ A·B 的分解成立。
输出 experiments/results/m_total_verify.json + 同名 .png。
既有部分数据（quantization_spectra.json / spectral_filter_R*.json，9 月）为
单点测量；本脚本给的是训练后全管线的完整响应曲线。

用法:
  python experiments/spectral/m_total_verify.py \
    --ckpt checkpoints_sonn_s015_200/best_model.pth \
    --data-pts data/scanobjectnn_test_points.npy \
    --data-lbl data/scanobjectnn_test_labels.npy \
    --num-classes 15 --batch 16 \
    --out experiments/results/m_total_verify.json
"""
import argparse
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from experiments.common import (  # noqa: E402
    build_model, load_checkpoint, load_points_and_labels, save_json, timestamp,
)
from experiments.spectral.spectral import radial_power  # noqa: E402
from vheat3d.modules.vheat3d_migrated import HeatBlock3D  # noqa: E402


def fit_log_linear(radii, response, eps=1e-30):
    """log response vs r² 的最小二乘，返回 (slope, intercept, R²)；只取 response>eps 的 bin。"""
    r2 = np.asarray(radii, dtype=np.float64) ** 2
    resp = np.asarray(response, dtype=np.float64)
    keep = resp > eps
    r2, y = r2[keep], np.log(resp[keep])
    if len(r2) < 3:
        return float('nan'), float('nan'), float('nan')
    A = np.vstack([r2, np.ones_like(r2)]).T
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum()) + 1e-12
    return float(coef[0]), float(coef[1]), float(1.0 - ss_res / ss_tot)


def linear_fit(xs, ys):
    """普通线性回归 y = a·x + b，返回 (a, b, R²)。"""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    if len(xs) < 2:
        return float('nan'), float('nan'), float('nan')
    A = np.vstack([xs, np.ones_like(xs)]).T
    coef, _, _, _ = np.linalg.lstsq(A, ys, rcond=None)
    pred = A @ coef
    ss_res = float(((ys - pred) ** 2).sum())
    ss_tot = float(((ys - ys.mean()) ** 2).sum()) + 1e-12
    return float(coef[0]), float(coef[1]), float(1.0 - ss_res / ss_tot)


class FieldProbe:
    """一次前向抓取：voxelization 出口 + 各热扩散算子(block.op)出入口。

    挂 op 级而非块级：块含残差分支+LayerNorm，整块谱比会被归一化的非线性
    重整污染（10-14 冒烟实测 B 斜率为正）；op(x,mask,freq_embed) 是纯扩散
    算子（DCT 域 exp(−k·τ‖ω‖²)），其谱比才是公式里的 k·τ 项。
    """

    def __init__(self, model):
        self.model = model
        self.caps = {}
        self.handles = []
        self.blocks = [m for m in model.modules() if isinstance(m, HeatBlock3D)]
        self.ops = [m.op for m in self.blocks]

    def _install(self):
        model = self.model
        self.caps = {}

        def vox_hook(module, inputs, output):
            self.caps['vox'] = output[0].detach().to('cpu')

        self.handles = [model.voxelization.register_forward_hook(vox_hook)]
        for i, op in enumerate(self.ops):
            def pre(module, inputs, i=i):
                self.caps[f'in{i}'] = inputs[0].detach().to('cpu')
                self.caps[f'kw{i}'] = tuple(a.detach().to('cpu') for a in inputs[1:]
                                            if torch.is_tensor(a))

            def post(module, inputs, output, i=i):
                self.caps[f'out{i}'] = output.detach().to('cpu')

            self.handles.append(op.register_forward_pre_hook(pre))
            self.handles.append(op.register_forward_hook(post))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--data-pts', default='data/scanobjectnn_test_points.npy')
    p.add_argument('--data-lbl', default='data/scanobjectnn_test_labels.npy')
    p.add_argument('--num-classes', type=int, default=15)
    p.add_argument('--backbone', default='small')
    p.add_argument('--grid', type=int, default=32)
    p.add_argument('--sigma', type=float, default=0.05,
                   help='建模时的 voxel_sigma（载入权重后各探测 σ 直接覆写 voxelization.sigma）')
    p.add_argument('--sigmas', type=float, nargs='+', default=[0.05, 0.15, 0.2])
    p.add_argument('--ref-sigma', type=float, default=1e-3, help='近二值参考体素化')
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--n-bins', type=int, default=12)
    p.add_argument('--out', required=True)
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_model(voxel_mode='gaussian', sigma=args.sigma, grid_size=args.grid,
                        backbone=args.backbone, device=device, num_classes=args.num_classes)
    load_checkpoint(model, args.ckpt, device=device)
    model.eval()

    pts, _ = load_points_and_labels(args.data_pts, args.data_lbl)
    x = torch.from_numpy(pts[:args.batch]).float()

    # 1) 确定各热块分辨率，取"输入输出同分辨率"的最细分辨率组
    probe = FieldProbe(model)
    shapes = {}

    def mk_pre(i):
        def pre(module, inputs):
            shapes[('in', i)] = tuple(inputs[0].shape[-3:])
        return pre

    def mk_post(i):
        def post(module, inputs, output):
            shapes[('out', i)] = tuple(output.shape[-3:])
        return post

    for i, op in enumerate(probe.ops):
        probe.handles.append(op.register_forward_pre_hook(mk_pre(i)))
        probe.handles.append(op.register_forward_hook(mk_post(i)))
    with torch.no_grad():
        model(x.to(device))
    probe.remove()

    matched = defaultdict(list)
    for i in range(len(probe.ops)):
        if shapes.get(('in', i)) and shapes[('in', i)] == shapes.get(('out', i)):
            matched[shapes[('in', i)]].append(i)
    if not matched:
        raise SystemExit('no resolution-matched heat op found; cannot measure diffusion response')
    fin_res = max(matched.keys())  # 最细（最早 stage）= 32³；元组字典序恰好=分辨率序
    blk_ids = sorted(matched[fin_res])
    last_out_key = f'out{blk_ids[-1]}'
    print(f'[probe] heat blocks total={len(probe.blocks)}, matched@{fin_res}: {blk_ids}')

    # 2) 各 σ 前向采谱（首个 σ 顺带捕获 op 复调参数 mask/freq_embed 与通道数）
    sigmas = sorted(set(list(args.sigmas) + [args.ref_sigma]))
    spectra, op_kw, op_chan = {}, {}, {}
    for s in sigmas:
        model.voxelization.sigma = float(s)
        probe = FieldProbe(model)
        probe._install()
        try:
            with torch.no_grad():
                model(x.to(device))
            caps = dict(probe.caps)
        finally:
            probe.remove()
        bin_r, bin_v = radial_power(caps['vox'], n_bins=args.n_bins)
        entry = {'radii': bin_r, 'vox': bin_v}
        for i in blk_ids:
            _, v_in = radial_power(caps[f'in{i}'], n_bins=args.n_bins)
            _, v_out = radial_power(caps[f'out{i}'], n_bins=args.n_bins)
            entry[f'in{i}'], entry[f'out{i}'] = v_in, v_out
        spectra[s] = entry
        if s == sigmas[0]:
            op_kw = {i: caps.get(f'kw{i}', ()) for i in blk_ids}
            op_chan = {i: int(caps[f'in{i}'].shape[1]) for i in blk_ids}
    ref = args.ref_sigma

    # 3) 三类响应曲线（全部对同一近二值参考取比）
    curves, fits = {}, {}

    def resp(curve_key, num, den):
        r = spectra[sig_list[0]]['radii'] if sig_list else None
        vals = spectra[num[0]][num[1]] / (spectra[den[0]][den[1]] + 1e-30)
        curves[curve_key] = {'radii': spectra[num[0]]['radii'].tolist(), 'response': vals.tolist()}
        sl, ic, r2 = fit_log_linear(spectra[num[0]]['radii'], vals)
        fits[curve_key] = {'slope': sl, 'intercept': ic, 'r2_gauss': r2}
        return vals

    sig_list = [s for s in sigmas if s != ref]

    # A(r,σ)：体素化 splat 响应
    for s in sig_list:
        resp(f'A_splat@sigma={s}', (s, 'vox'), (ref, 'vox'))
    # B(r,σ)：逐 op 谱比 + 组乘积（真实输入，每 σ 各测一次；动态 α 下随 σ 变化）
    for s in sig_list:
        log_b = np.zeros(args.n_bins)
        for i in blk_ids:
            v_i = (spectra[s][f'out{i}'] + 1e-30) / (spectra[s][f'in{i}'] + 1e-30)
            curves[f'B_op{i}@sigma={s}'] = {'radii': spectra[s]['radii'].tolist(), 'response': v_i.tolist()}
            sl, ic, r2 = fit_log_linear(spectra[s]['radii'], v_i)
            fits[f'B_op{i}@sigma={s}'] = {'slope': sl, 'intercept': ic, 'r2_gauss': r2}
            log_b += np.log(v_i + 1e-30)
        vals_b = np.exp(log_b)
        curves[f'B_heat@sigma={s}'] = {'radii': spectra[s]['radii'].tolist(), 'response': vals_b.tolist()}
        sl, ic, r2 = fit_log_linear(spectra[s]['radii'], vals_b)
        fits[f'B_heat@sigma={s}'] = {'slope': sl, 'intercept': ic, 'r2_gauss': r2}
    # C(r,σ)：复合段（vox → 最后一个同分辨率热块出口）
    for s in sig_list:
        resp(f'C_segment@sigma={s}', (s, last_out_key), (ref, last_out_key))

    # W(r)：白噪声探针——用真实前向捕获的 mask/freq_embed 复调 op，直接读 |M_op(ω)|
    g = torch.Generator().manual_seed(0)
    white_log_prod = {}
    for i in blk_ids:
        c_in = op_chan[i]
        noise = torch.randn(x.size(0), c_in, *fin_res, generator=g)
        op = probe.ops[i]
        call_args = (noise.to(device),) + tuple(t.to(device) for t in op_kw[i])
        with torch.no_grad():
            y = op(*call_args)
        _, pin = radial_power(noise, n_bins=args.n_bins)
        _, pout = radial_power(y.detach().cpu().float(), n_bins=args.n_bins)
        v_w = pout / (pin + 1e-30)
        curves[f'W_op{i}@noise'] = {'radii': spectra[sig_list[0]]['radii'].tolist(), 'response': v_w.tolist()}
        sl, ic, r2 = fit_log_linear(spectra[sig_list[0]]['radii'], v_w)
        fits[f'W_op{i}@noise'] = {'slope': sl, 'intercept': ic, 'r2_gauss': r2}
        white_log_prod[i] = v_w
    if len(blk_ids) > 1:
        v_wp = np.prod(np.stack([white_log_prod[i] for i in blk_ids]), axis=0)
        curves['W_heat@noise'] = {'radii': spectra[sig_list[0]]['radii'].tolist(), 'response': v_wp.tolist()}
        sl, ic, r2 = fit_log_linear(spectra[sig_list[0]]['radii'], v_wp)
        fits['W_heat@noise'] = {'slope': sl, 'intercept': ic, 'r2_gauss': r2}

    # 4) 结构检验
    s_in = [fits[f'A_splat@sigma={s}']['slope'] for s in sig_list]
    s_heat = [fits[f'B_heat@sigma={s}']['slope'] for s in sig_list]
    s_comp = [fits[f'C_segment@sigma={s}']['slope'] for s in sig_list]
    add_res = [c - i for c, i in zip(s_comp, s_in)]  # 复合斜率 − splat 斜率 ≈ 热斜率
    sig2 = [s * s for s in sig_list]
    sig_slope, sig_ic, sig_r2 = linear_fit(sig2, s_in)

    payload = {
        'meta': {
            'ckpt': args.ckpt, 'sigmas': sig_list, 'ref_sigma': ref,
            'batch': args.batch, 'n_bins': args.n_bins, 'grid': args.grid,
            'device': device, 'timestamp': timestamp(),
            'matched_heat_blocks': {'resolution': list(fin_res), 'indices': blk_ids},
            'note': '经验传递函数=同批点云下与近二值参考的逐bin功率谱之比；'
                    'A=splat σ项（对近二值参考的相对响应，斜率∝σ² 即公式 σ²/2 项）；'
                    'B=同分辨率热扩散算子(block.op)谱比——真实输入上随 σ 变化是动态 α '
                    '的输入自适应性；W=白噪声探针直接读 |M_op(ω)|；C=复合段实测。'
                    '训练后系统含残差+归一化自校准，与理想核的偏差照实记录',
        },
        'curves': curves,
        'fits': fits,
        'sigma_linearity': {'slope_vs_sigma2': sig_slope, 'intercept': sig_ic, 'r2': sig_r2},
        'diffusion_whitenoise': {
            'per_op': [{'op': i, 'slope': fits[f'W_op{i}@noise']['slope'],
                        'r2_gauss': fits[f'W_op{i}@noise']['r2_gauss']} for i in blk_ids],
            'product': fits.get('W_heat@noise', {}),
        },
        'heat_response': {'slope_mean': float(np.mean(s_heat)), 'slope_std': float(np.std(s_heat)),
                          'per_sigma': [{'sigma': s, 'slope': v} for s, v in zip(sig_list, s_heat)]},
        'additivity': {'residual_mean': float(np.mean(add_res)), 'residual_std': float(np.std(add_res)),
                       'heat_slope_mean': float(np.mean(s_heat)),
                       'per_sigma': [{'sigma': s, 's_comp_minus_s_in': v}
                                     for s, v in zip(sig_list, add_res)]},
    }
    save_json(args.out, payload)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        ax = axes[0]
        for s in sig_list:
            cur = curves[f'A_splat@sigma={s}']
            ax.plot(np.array(cur['radii']) ** 2, np.log(np.maximum(cur['response'], 1e-30)),
                    'o-', ms=3, label=f'splat σ={s}')
        cur = curves[f'B_heat@sigma={sig_list[0]}']
        ax.plot(np.array(cur['radii']) ** 2, np.log(np.maximum(cur['response'], 1e-30)),
                's--', ms=3, color='gray', label=f'heat blocks @{fin_res}')
        for s in sig_list:
            cur = curves[f'C_segment@sigma={s}']
            ax.plot(np.array(cur['radii']) ** 2, np.log(np.maximum(cur['response'], 1e-30)),
                    '^:', ms=3, alpha=0.7, label=f'segment σ={s}')
        ax.set_xlabel(r'$\|\omega\|^2$ (normalized)')
        ax.set_ylabel('log response')
        ax.set_title('M_total(ω) empirical response @matched res')
        ax.legend(fontsize=6)
        ax.grid(alpha=0.3)
        ax = axes[1]
        ax.plot(sig2, s_in, 'o', label=r'$s_{in}(\sigma)$')
        xs = np.linspace(0, max(sig2) * 1.05, 10)
        ax.plot(xs, sig_slope * xs + sig_ic, '-',
                label=f'fit vs $\\sigma^2$: R²={sig_r2:.3f}')
        ax.axhline(float(np.mean(s_heat)), color='gray', ls='--',
                   label=f'heat slope k·τ_eff={np.mean(s_heat):.3f}±{np.std(s_heat):.3f}')
        ax.plot(sig2, add_res, 'd', color='firebrick',
                label='segment−splat (should sit on heat line)')
        ax.set_xlabel(r'$\sigma^2$')
        ax.set_ylabel('fitted slope')
        ax.set_title('σ-term structure & additivity')
        ax.legend(fontsize=6)
        ax.grid(alpha=0.3)
        png = args.out[:-5] + '.png' if args.out.endswith('.json') else args.out + '.png'
        fig.savefig(png, dpi=150, bbox_inches='tight')
        print(f'[OK] wrote {png}')
    except Exception as e:  # png 失败不影响 json 交付
        print(f'[WARN] png skipped: {e}', file=sys.stderr)

    print(f"[OK] wrote {args.out} | σ-linearity R²={sig_r2:.3f} "
          f"heat slope={np.mean(s_heat):.4f}±{np.std(s_heat):.4f} "
          f"additivity residual={np.mean(add_res):+.4f}±{np.std(add_res):.4f}")


if __name__ == '__main__':
    main()
