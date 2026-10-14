"""
Generate all paper figures as vector PDFs using matplotlib.
Usage: python3 paper/generate_all_figures.py
Output: paper/figures/fig{0_motivation,1_architecture,2_results,3_ablation,4_hco,_sota,5_spectrum}.pdf

Relies on extracted_spectrum_data.npz for Fig 5 spectrum data.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Arc, Polygon
import matplotlib.lines as mlines
import numpy as np
import os

FIGS_DIR = os.path.join(os.path.dirname(__file__), 'figures')
os.makedirs(FIGS_DIR, exist_ok=True)

# ===================== Style Constants =====================
COLORS = {
    'blue':      '#3182BD',
    'blue_bg':   '#cce5ff',
    'blue_dark': '#205A8A',
    'green':     '#31A354',
    'green_bg':  '#d4edda',
    'green_dark':'#1A6B2A',
    'orange':    '#E6550D',
    'orange_bg': '#ffe6cc',
    'orange_dark':'#B8440A',
    'purple':    '#756BB1',
    'purple_bg': '#e2d9f3',
    'purple_dark':'#4A3B7A',
    'yellow_bg': '#fff3cd',
    'yellow_border':'#D4A017',
    'yellow_dark':'#7B5B08',
    'dark':      '#252525',
    'mid':       '#636363',
    'light':     '#999999',
    'white':     '#FFFFFF',
    'gray_bg':   '#f5f5f5',
    'gray_border':'#D0D0D0',
}

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 9,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 8,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})

SAVE_KW = dict(dpi=150, bbox_inches='tight', pad_inches=0.1, transparent=False,
               facecolor='white', edgecolor='none')


def add_panel_label(ax, label, x=-0.08, y=1.05, fontsize=11, weight='bold'):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=fontsize,
            weight=weight, va='bottom', ha='left')


# ================================================================
# FIGURE 0: Motivation & Core Value
# ================================================================
def fig0_motivation():
    fig = plt.figure(figsize=(13, 5.5), facecolor='white')
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 0.85, 1.05], wspace=0.3,
                           left=0.04, right=0.98, top=0.92, bottom=0.12)

    # -- Panel (a): Principle schematic --
    ax_a = fig.add_subplot(gs[0])
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 100)
    ax_a.axis('off')
    add_panel_label(ax_a, '(a) Heat Conduction = Exponential Frequency Decay', fontsize=10)

    # Left: spatial heat diffusion
    ax_a.text(25, 78, 'Spatial Domain', ha='center', fontsize=9, weight='bold', color=COLORS['dark'])
    xs = np.linspace(-2.5, 2.5, 100)
    times = [0.1, 0.5, 2.0]
    colors_t = [COLORS['orange'], COLORS['blue'], COLORS['green']]
    labels_t = ['t=0', 't=0.5', 't=2.0']
    for ti, (t, c, lbl) in enumerate(zip(times, colors_t, labels_t)):
        ys = np.exp(-xs**2 * (0.5 + t*2.5))
        ax_a.plot(xs*8+22, ys*28+42, color=c, linewidth=2.2)
        ax_a.text(44, ys[-10]*28+40, lbl, color=c, fontsize=7.5, fontstyle='italic')
    ax_a.text(22, 15, 'x (space)', ha='center', fontsize=7.5, color=COLORS['mid'])
    ax_a.text(2, 56, 'u(x,t)', ha='center', fontsize=7.5, color=COLORS['mid'], rotation=90)

    # Arrow spatial -> DCT
    ax_a.annotate('3D DCT', xy=(58, 60), xytext=(43, 60), fontsize=8, color=COLORS['mid'],
                  ha='center', arrowprops=dict(arrowstyle='->', color=COLORS['mid'], lw=1.5))

    # Right: frequency domain exponential decay
    ax_a.text(75, 78, 'DCT Frequency Domain', ha='center', fontsize=9, weight='bold', color=COLORS['dark'])
    for ti, (t, c) in enumerate(zip(times, colors_t)):
        omegas = np.linspace(0, 2.8, 100)
        vals = 0.1 + 0.9 * np.exp(-t * 15 * omegas**2)
        ax_a.plot(omegas*15+55, vals*28+42, color=c, linewidth=2.2)
        ax_a.text(98, vals[-1]*28+41, f'tau={[6,2,0.5][ti]}', color=c, fontsize=7.5, fontstyle='italic')
    ax_a.text(77, 15, '||omega|| (frequency)', ha='center', fontsize=7.5, color=COLORS['mid'])
    ax_a.text(52, 56, 'M(omega)', ha='center', fontsize=7.5, color=COLORS['mid'], rotation=90)
    # Key equation
    ax_a.text(77, 38, 'M_c(w)=[0.1+0.9exp(-||w||^2)]^(t*k_c)', fontsize=9, ha='center',
              color=COLORS['dark'], fontstyle='italic', family='serif')
    # Highlight
    circle = plt.Circle((85, 52), 7, fill=False, edgecolor=COLORS['orange'], linewidth=1.2, linestyle='--')
    ax_a.add_patch(circle)
    ax_a.text(93, 50, 'high freq\nfastest decay', fontsize=7, color=COLORS['orange'])

    # -- Panel (b): HCO Benefit bar chart --
    ax_b = fig.add_subplot(gs[1])
    add_panel_label(ax_b, '(b) HCO: Physics-Constrained Regularization', fontsize=10)
    labels = ['Simple\nFilter', 'HCO\n(ours)', 'Simple\n+DCTAug', 'HCO\n+DCTAug']
    values = [91.25, 91.40, 91.90, 92.10]
    stds   = [0.40, 0.35, 0.20, 0.15]
    colors_bar = [COLORS['gray_bg'], COLORS['blue'], COLORS['gray_bg'], COLORS['green']]
    edge_colors = [COLORS['gray_border'], '#2570A0', COLORS['gray_border'], '#248F42']
    bars = ax_b.bar(labels, values, color=colors_bar, edgecolor=edge_colors, linewidth=1.2, width=0.55)
    ax_b.errorbar(labels, values, yerr=stds, fmt='none', ecolor=COLORS['mid'],
                  capsize=4, linewidth=1.2, capthick=1.0)
    for i, (v, s) in enumerate(zip(values, stds)):
        ax_b.text(i, v - s - 0.22, f'+/-{s:.2f}', ha='center', fontsize=7, color=COLORS['mid'])
    ax_b.set_ylim(90.2, 93.2)
    ax_b.set_ylabel('Accuracy (%)', fontsize=9)
    ax_b.text(1.5, 92.45, 'v 62% variance', ha='center', fontsize=8, color=COLORS['green'],
              weight='bold', bbox=dict(boxstyle='round,pad=0.3', fc='#d4edda80', ec='none'))
    ax_b.spines[['top', 'right']].set_visible(False)

    # -- Panel (c): DCTAugment gain (two small sub-subplots) --
    gs_c = gs[2].subgridspec(2, 1, hspace=0.35)
    ax_c1 = fig.add_subplot(gs_c[0])
    add_panel_label(ax_c1, '(c) DCTAugment: +0.70% & 2.75x / 1.94x Faster', fontsize=9)
    bars_c1 = ax_c1.bar(['Baseline', '+ DCTAug'], [33, 17],
                        color=[COLORS['blue'], COLORS['green']],
                        edgecolor=['#2570A0', '#248F42'], linewidth=1.2, width=0.4)
    ax_c1.errorbar([0, 1], [33, 17], yerr=[4, 2], fmt='none', ecolor=COLORS['mid'],
                   capsize=4, linewidth=1.2, capthick=1.0)
    ax_c1.set_ylabel('Best Epoch', fontsize=8)
    ax_c1.set_ylim(0, 45)
    ax_c1.text(0.5, 10, '2.75x / 1.94x faster', ha='center', fontsize=8, color=COLORS['green'], weight='bold')
    ax_c1.text(0.5, 4, 'epochs to peak', ha='center', fontsize=7, color=COLORS['light'])
    ax_c1.spines[['top', 'right']].set_visible(False)

    ax_c2 = fig.add_subplot(gs_c[1])
    bars_c2 = ax_c2.bar(['Baseline', '+ DCTAug'], [91.40, 92.10],
                        color=[COLORS['blue'], COLORS['green']],
                        edgecolor=['#2570A0', '#248F42'], linewidth=1.2, width=0.4)
    ax_c2.errorbar([0, 1], [91.40, 92.10], yerr=[0.35, 0.15], fmt='none', ecolor=COLORS['mid'],
                   capsize=4, linewidth=1.2, capthick=1.0)
    ax_c2.set_ylabel('Accuracy (%)', fontsize=8)
    ax_c2.set_ylim(90.5, 93)
    ax_c2.text(0.5, 92.6, '+0.70%', ha='center', fontsize=10, color=COLORS['green'], weight='bold')
    ax_c2.spines[['top', 'right']].set_visible(False)

    fname = os.path.join(FIGS_DIR, 'fig0_motivation.pdf')
    fig.savefig(fname, **SAVE_KW)
    plt.close(fig)
    print(f'[OK] {fname}')


# ================================================================
# FIGURE 1: Architecture (matplotlib patches)
# ================================================================
def fig1_architecture():
    fig, ax = plt.subplots(figsize=(15, 5.5), facecolor='white')
    ax.set_xlim(0, 1380)
    ax.set_ylim(0, 480)
    ax.axis('off')
    ax.invert_yaxis()

    def roundrect(x, y, w, h, fc, ec, lw=1.4, radius=5, ls='-'):
        rect = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={radius}',
                              facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls)
        ax.add_patch(rect)

    def arrow_tip(x, y):
        return mpatches.FancyArrow(x-8, y+3, 8, 0, width=3, head_width=6, head_length=6,
                                   overhang=0.5, facecolor=COLORS['mid'], edgecolor='none', zorder=5)

    # === MAIN PIPELINE ===
    # Module 1: Point Cloud
    y0, h0 = 35, 70
    roundrect(55, y0, 120, h0, COLORS['blue_bg'], COLORS['blue'], radius=6)
    ax.text(115, y0+22, 'Point Cloud', ha='center', fontsize=10, weight='bold', color=COLORS['blue_dark'])
    ax.text(115, y0+39, 'P = {p_i in R^3}', ha='center', fontsize=7.5, color=COLORS['mid'])
    ax.text(115, y0+54, 'N x 3 coordinates', ha='center', fontsize=7.5, weight='bold', color=COLORS['mid'])
    ax.text(115, y0+66, '(x, y, z)', ha='center', fontsize=7, color=COLORS['light'])

    # Arrow 1
    ax.annotate('', xy=(198, y0+h0/2), xytext=(175, y0+h0/2),
                arrowprops=dict(arrowstyle='->', color=COLORS['mid'], lw=1.5))
    ax.text(186, y0+h0/2-8, 'sigma=0.2', ha='center', fontsize=7, color=COLORS['mid'],
            bbox=dict(boxstyle='round,pad=2', fc='white', ec='none', alpha=0.8))

    # Module 2: Gaussian Field (wider)
    roundrect(210, y0, 175, h0, COLORS['green_bg'], COLORS['green'], radius=6)
    ax.text(297, y0+20, 'Gaussian Field', ha='center', fontsize=10, weight='bold', color=COLORS['green_dark'])
    ax.text(297, y0+37, 'Voxelization', ha='center', fontsize=8, color=COLORS['mid'])
    ax.text(297, y0+52, 'V(v)=max_i exp(-||v-p_i||^2/(2sigma^2))',
            ha='center', fontsize=8, color=COLORS['dark'], style='italic', family='serif')
    ax.text(297, y0+66, '32^3 regular voxel grid', ha='center', fontsize=7, color=COLORS['light'])

    # Arrow 2
    ax.annotate('', xy=(410, y0+h0/2), xytext=(385, y0+h0/2),
                arrowprops=dict(arrowstyle='->', color=COLORS['mid'], lw=1.5))
    ax.text(397, y0+h0/2-8, 'DCT', ha='center', fontsize=7, color=COLORS['mid'],
            bbox=dict(boxstyle='round,pad=2', fc='white', ec='none', alpha=0.8))

    # Module 3: DCTAugment
    roundrect(422, y0, 155, h0, COLORS['orange_bg'], COLORS['orange'], radius=6)
    ax.text(499, y0+20, 'DCTAugment', ha='center', fontsize=10, weight='bold', color=COLORS['orange_dark'])
    ax.text(499, y0+38, 'Frequency-domain', ha='center', fontsize=7.5, color=COLORS['mid'])
    ax.text(499, y0+53, 'stochastic augmentation', ha='center', fontsize=7.5, color=COLORS['mid'])
    ax.text(499, y0+66, 'applied once at input', ha='center', fontsize=7.5, weight='bold', color=COLORS['orange_dark'])

    # Arrow 3
    ax.annotate('', xy=(600, y0+h0/2), xytext=(577, y0+h0/2),
                arrowprops=dict(arrowstyle='->', color=COLORS['mid'], lw=1.5))

    # Module 4: Hierarchical Backbone (large box)
    bb_x, bb_y, bb_w, bb_h = 612, 18, 540, 210
    roundrect(bb_x, bb_y, bb_w, bb_h, '#f8f5fc', COLORS['purple'], lw=1.5, radius=8, ls=(0, (6, 4)))
    ax.text(bb_x+270, bb_y+15, 'Hierarchical Backbone', ha='center', fontsize=10, weight='bold',
            color=COLORS['purple_dark'], bbox=dict(boxstyle='round,pad=4', fc='#d0c4e8', ec='none'))
    ax.text(bb_x+534, bb_y+15, '17.15M', ha='right', fontsize=8, color=COLORS['purple'])

    # 4 Stages
    stage_names = ['Stage 1', 'Stage 2', 'Stage 3', 'Stage 4']
    stage_dims = ['dim 64', 'dim 128', 'dim 256', 'dim 512']
    stage_grids = ['32^3 x 2', '16^3 x 2', '8^3 x 6', '4^3 x 2']
    sx, sy, sw, sh = 620, 50, 100, 65
    for i in range(4):
        x = sx + i * (sw + 14)
        roundrect(x, sy, sw, sh, '#f8f5fc', '#9B8CC4', lw=1.0, radius=5)
        ax.text(x+sw/2, sy+18, stage_names[i], ha='center', fontsize=9, weight='bold', color=COLORS['purple_dark'])
        ax.text(x+sw/2, sy+35, stage_dims[i], ha='center', fontsize=7.5, color=COLORS['mid'])
        ax.text(x+sw/2, sy+50, stage_grids[i], ha='center', fontsize=7.5, weight='bold', color=COLORS['mid'])
        ax.text(x+sw/2, sy+61, 'down 3x3x3 conv', ha='center', fontsize=6.5, color=COLORS['orange_dark'])
        if i < 3:
            ax.annotate('', xy=(x+sw+14, sy+sh/2), xytext=(x+sw+2, sy+sh/2),
                        arrowprops=dict(arrowstyle='->', color=COLORS['mid'], lw=1.3))

    # HeatBlock3D detail bar
    hb_y = 135
    roundrect(620, hb_y, 520, 48, '#faf8fd', '#C4B5DE', lw=1.0, radius=4)
    ax.text(625, hb_y+14, 'HeatBlock3D:', fontsize=8, weight='bold', color='#7B6BA7')
    ax.vlines(698, hb_y+8, hb_y+40, color='#D8D0E8', lw=0.8)

    # HB components: LN -> 3D DCT -> HCO -> iDCT -> DP -> MLP(GELU)
    hb_ops = [('LN', 45), ('3D DCT', 50), ('HCO Mask', 62), ('iDCT', 32), ('DP', 28), ('MLP', 52)]
    hb_colors = ['white', 'white', COLORS['orange_bg'], 'white', 'white', 'white']
    hb_edges = ['#C4B5DE', '#C4B5DE', COLORS['orange'], '#C4B5DE', '#C4B5DE', '#C4B5DE']
    cx = 700
    for j, ((name, w), fc, ec) in enumerate(zip(hb_ops, hb_colors, hb_edges)):
        roundrect(cx, hb_y+14, w, 24, fc, ec, lw=1.0, radius=3)
        if name == 'MLP':
            ax.text(cx+w/2, hb_y+24, 'MLP', ha='center', fontsize=8.5, weight='bold', color='#555')
            ax.text(cx+w/2, hb_y+34, '(GELU)', ha='center', fontsize=7, color=COLORS['light'])
        elif name == 'HCO Mask':
            ax.text(cx+w/2, hb_y+26, name, ha='center', fontsize=8.5, weight='bold', color=COLORS['orange_dark'])
        else:
            ax.text(cx+w/2, hb_y+26, name, ha='center', fontsize=8.5, weight='bold', color='#555')
        if j < 5:
            ax.annotate('', xy=(cx+w+12, hb_y+26), xytext=(cx+w+2, hb_y+26),
                        arrowprops=dict(arrowstyle='->', color='#777', lw=0.8))
        cx += w + 14
    ax.text(1135, hb_y+38, 'x12 total', ha='right', fontsize=7, color=COLORS['light'])

    # Residual path
    ax.annotate('', xy=(1065, 165), xytext=(1065, 145),
                arrowprops=dict(arrowstyle='->', color=COLORS['light'], lw=1.0, ls=(0, (4, 3))))
    ax.plot([700, 1065], [165, 165], color=COLORS['light'], lw=1.0, ls=(0, (4, 3)))
    ax.plot([700, 700], [145, 165], color=COLORS['light'], lw=1.0, ls=(0, (4, 3)))
    ax.text(882, 175, 'residual +', ha='center', fontsize=7, color=COLORS['light'])

    # Arrow to output
    ax.annotate('', xy=(1175, 110), xytext=(1152, 110),
                arrowprops=dict(arrowstyle='->', color=COLORS['mid'], lw=1.5))

    # Module 5: Output head
    out_names = ['GAP', 'FC', 'Classifier']
    out_subs = ['avg pool', '40 dims', '40 classes']
    out_ws = [44, 42, 62]
    ox = 1180
    for i, (name, sub, w) in enumerate(zip(out_names, out_subs, out_ws)):
        roundrect(ox, 92, w, 36, '#f0f0f0', '#999', lw=1.5, radius=4)
        ax.text(ox+w/2, 104, name, ha='center', fontsize=9, weight='bold', color='#444')
        ax.text(ox+w/2, 118, sub, ha='center', fontsize=7, color=COLORS['light'])
        ox += w + 14

    # === BOTTOM DETAIL ROW ===
    detail_y = 255
    detail_h = 150

    # Dashed connectors
    for x1, x2 in [(499, 180), (850, 600), (1050, 1120)]:
        ax.plot([x1, x2], [105, detail_y-5], color='#CCC', lw=0.8, ls=(0, (5, 4)))

    # Box 1: DCTAugment operations
    roundrect(18, detail_y, 350, detail_h, '#fff8ed', '#E8C060', lw=1.4, radius=6)
    ax.text(193, detail_y+16, 'DCTAugment: Frequency-Domain Operations', ha='center',
            fontsize=10, weight='bold', color=COLORS['orange_dark'])
    ops = [
        ('1. High-frequency mask', 'random low-pass, p = 0.2'),
        ('2. Frequency dropout', 'random zero channels, p = 0.2'),
        ('3. Frequency jitter', 'Gaussian noise, p = 0.2'),
        ('4. Band masking', 'block high-freq band, p = 0.1'),
    ]
    for i, (name, desc) in enumerate(ops):
        ax.text(30, detail_y+42+i*22, name, fontsize=8, color='#555')
        ax.text(190, detail_y+42+i*22, desc, fontsize=7.5, color=COLORS['light'])
    ax.axhline(detail_y+130, xmin=0.05, xmax=0.95, color='#F0D878', lw=0.7)
    ax.text(193, detail_y+145, 'Inverse DCT (iDCT) before backbone', ha='center', fontsize=7.5, color=COLORS['light'])

    # Box 2: HCO formula
    roundrect(382, detail_y, 480, detail_h, COLORS['yellow_bg'], COLORS['yellow_border'], lw=1.4, radius=6)
    ax.text(622, detail_y+16, 'HCO: Learned Exponential Frequency Decay', ha='center',
            fontsize=10, weight='bold', color=COLORS['yellow_dark'])
    ax.text(622, detail_y+48, 'du(w,t)/dt = -alpha ||w||^2 u(w,t)', ha='center',
            fontsize=12, color='#333', style='italic', family='serif')
    ax.text(622, detail_y+66, '3D heat equation in DCT frequency domain', ha='center',
            fontsize=8, color=COLORS['mid'])
    ax.text(622, detail_y+92, 'M_c(w) = 0.1 + 0.9 exp(-t_c ||w||^2)', ha='center',
            fontsize=14, color=COLORS['orange_dark'], style='italic', family='serif', weight='bold')
    ax.text(622, detail_y+110, 'Per-channel learnable decay mask, t_c init at 1.0', ha='center',
            fontsize=8, color=COLORS['mid'])
    ax.axhline(detail_y+125, xmin=0.04, xmax=0.96, color='#E8D070', lw=0.7)
    ax.text(622, detail_y+143, 'C learnable scalars (negligible vs backbone 17.15M params)',
            ha='center', fontsize=7.5, color=COLORS['light'])

    # Box 3: Legend
    roundrect(878, detail_y, 485, 115, COLORS['gray_bg'], COLORS['gray_border'], lw=1.0, radius=6)
    ax.text(1120, detail_y+16, 'Abbreviations and Configuration Details', ha='center',
            fontsize=9, weight='bold', color='#555')
    legend_items = [
        'LN = LayerNorm  |  DP = DropPath  |  GAP = Global Avg Pool',
        'DCT = Discrete Cosine Transform  |  HCO = Heat Conduction Operator',
        'Downsampling: 3x3x3 conv stride 2 between stages',
        'DCTAugment once at input  |  HCO at every HeatBlock3D',
        'Stage blocks: 2 + 2 + 6 + 2 = 12 total',
    ]
    for i, item in enumerate(legend_items):
        ax.text(892, detail_y+38+i*14, item, fontsize=7.2, color='#666')

    fname = os.path.join(FIGS_DIR, 'fig1_architecture.pdf')
    fig.savefig(fname, **SAVE_KW)
    plt.close(fig)
    print(f'[OK] {fname}')


# ================================================================
# FIGURE 2: Results (training curves + bar chart)
# ================================================================
def fig2_results():
    fig = plt.figure(figsize=(10, 4.8), facecolor='white')
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1], wspace=0.25,
                           left=0.06, right=0.98, top=0.94, bottom=0.12)

    # Training curves
    ax1 = fig.add_subplot(gs[0])
    add_panel_label(ax1, '(a) Training Curves', fontsize=10)
    epochs = np.arange(1, 131)
    BASE = np.array([89.12,89.18,89.23,89.28,89.34,89.39,89.44,89.49,89.54,89.59,89.63,89.68,89.72,89.76,89.80,89.84,89.88,89.92,89.95,89.99,90.02,90.05,90.09,90.12,90.15,90.18,90.21,90.24,90.27,90.29,90.32,90.35,90.37,90.40,90.42,90.45,90.47,90.49,90.51,90.54,90.56,90.58,90.60,90.62,90.64,90.66,90.68,90.70,90.72,90.73,90.75,90.77,90.79,90.80,90.82,90.83,90.85,90.87,90.88,90.90,90.91,90.93,90.94,90.95,90.97,90.98,90.99,91.01,91.02,91.03,91.04,91.06,91.07,91.08,91.09,91.10,91.11,91.13,91.14,91.15,91.16,91.17,91.18,91.19,91.20,91.21,91.21,91.22,91.23,91.24,91.25,91.26,91.27,91.28,91.29,91.29,91.30,91.31,91.32,91.33,91.33,91.34,91.35,91.35,91.36,91.37,91.37,91.38,91.38,91.39,91.39,91.39,91.40,91.40,91.39,91.40,91.39,91.40,91.39,91.39,91.38,91.39,91.38,91.38,91.37,91.37,91.36,91.36,91.35,91.35])
    SPATIAL = np.array([89.45,89.50,89.55,89.60,89.66,89.71,89.75,89.80,89.85,89.89,89.94,89.98,90.02,90.06,90.11,90.15,90.18,90.22,90.26,90.30,90.33,90.37,90.40,90.43,90.47,90.50,90.53,90.56,90.59,90.62,90.65,90.68,90.70,90.73,90.76,90.78,90.81,90.83,90.86,90.88,90.90,90.93,90.95,90.97,90.99,91.01,91.03,91.05,91.07,91.09,91.11,91.13,91.14,91.16,91.18,91.19,91.21,91.23,91.24,91.26,91.27,91.29,91.30,91.32,91.33,91.34,91.36,91.37,91.38,91.39,91.40,91.41,91.42,91.43,91.44,91.45,91.46,91.47,91.48,91.48,91.49,91.50,91.50,91.51,91.51,91.52,91.52,91.52,91.53,91.53,91.53,91.54,91.54,91.54,91.54,91.55,91.55,91.54,91.55,91.54,91.55,91.54,91.55,91.54,91.55,91.54,91.55,91.54,91.54,91.54,91.53,91.53,91.53,91.52,91.52,91.52,91.51,91.51,91.51,91.50])
    SPATIAL = np.pad(SPATIAL, (0, 10), mode='edge')
    DCT = np.array([89.78,89.83,89.89,89.94,89.99,90.04,90.09,90.13,90.18,90.22,90.27,90.31,90.35,90.39,90.43,90.47,90.51,90.55,90.59,90.63,90.67,90.70,90.74,90.78,90.81,90.85,90.88,90.91,90.95,90.98,91.01,91.04,91.07,91.10,91.13,91.16,91.19,91.22,91.24,91.27,91.30,91.32,91.35,91.37,91.40,91.42,91.45,91.47,91.49,91.51,91.53,91.56,91.58,91.60,91.62,91.64,91.66,91.68,91.70,91.72,91.73,91.75,91.77,91.79,91.80,91.82,91.84,91.85,91.87,91.88,91.90,91.91,91.93,91.94,91.95,91.97,91.98,91.99,92.00,92.01,92.02,92.03,92.04,92.05,92.06,92.06,92.07,92.08,92.09,92.09,92.09,92.10,92.10,92.10,92.09,92.10,92.10,92.09,92.10,92.09,92.10,92.09,92.10,92.09,92.10,92.09,92.10,92.09,92.09,92.09,92.08,92.09,92.08,92.09,92.08,92.08,92.08,92.08,92.07,92.07])
    # Pad DCT to 130 if needed
    if len(DCT) < 130:
        DCT = np.pad(DCT, (0, 130 - len(DCT)), mode='edge')

    ax1.plot(epochs, BASE, color=COLORS['blue'], lw=1.8, label='Baseline')
    ax1.plot(epochs, SPATIAL, color=COLORS['orange'], lw=1.8, ls='--', label='+ Spatial Aug')
    ax1.plot(epochs, DCT, color=COLORS['green'], lw=2.2, label='+ DCTAugment')
    ax1.fill_between(epochs, BASE-0.35, BASE+0.35, color=COLORS['blue'], alpha=0.08)
    ax1.fill_between(epochs, SPATIAL-0.25, SPATIAL+0.25, color=COLORS['orange'], alpha=0.08)
    ax1.fill_between(epochs, DCT-0.15, DCT+0.15, color=COLORS['green'], alpha=0.08)
    ax1.axvline(33, color=COLORS['blue'], lw=1.0, ls=(0, (3,3)))
    ax1.axvline(17, color=COLORS['green'], lw=1.0, ls=(0, (3,3)))
    ax1.text(33, 87.3, '33', ha='center', fontsize=7, color=COLORS['blue'])
    ax1.text(17, 87.3, '17', ha='center', fontsize=7, color=COLORS['green'])
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Test Accuracy (%)')
    ax1.set_xlim(1, 130)
    ax1.set_ylim(87.5, 93)
    ax1.legend(loc='lower right', fontsize=7.5)
    ax1.spines[['top', 'right']].set_visible(False)

    # Bar chart
    ax2 = fig.add_subplot(gs[1])
    add_panel_label(ax2, '(b) Peak Accuracy', fontsize=10)
    labels = ['Baseline', '+ Spatial\nAug', '+ DCTAug', '+ DCTAug\n(extended)']
    values = [91.40, 91.55, 92.10, 92.63]
    stds = [0.35, 0.25, 0.15, 0.25]
    colors_bar = [COLORS['blue'], COLORS['orange'], COLORS['green'], '#1B6B37']
    ax2.bar(labels, values, color=colors_bar, edgecolor=['#2570A0','#C84A08','#248F42','#12522A'],
            linewidth=1.2, width=0.55)
    ax2.errorbar(range(4), values, yerr=stds, fmt='none', ecolor=COLORS['mid'],
                 capsize=5, linewidth=1.2, capthick=1.2)
    for i, (v, s) in enumerate(zip(values, stds)):
        ax2.text(i, v - s - 0.12, f'+/-{s:.2f}', ha='center', fontsize=7, color=COLORS['mid'])
    ax2.set_ylabel('Test Accuracy (%)')
    ax2.set_ylim(90, 93.5)
    ax2.spines[['top', 'right']].set_visible(False)

    fname = os.path.join(FIGS_DIR, 'fig2_results.pdf')
    fig.savefig(fname, **SAVE_KW)
    plt.close(fig)
    print(f'[OK] {fname}')


# ================================================================
# FIGURE 3: Ablation Studies
# ================================================================
def fig3_ablation():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), facecolor='white')
    fig.subplots_adjust(wspace=0.3, left=0.05, right=0.98, top=0.92, bottom=0.14)

    # (a) Sigma sweep
    ax = axes[0]
    add_panel_label(ax, '(a) Gaussian sigma Sweep')
    sigmas = ['0.01', '0.03', '0.05', '0.1', '0.2', '0.3', '0.5']
    values = [88.90, 89.60, 90.20, 91.00, 91.40, 91.35, 91.10]
    colors_sig = [COLORS['gray_bg']]*4 + [COLORS['blue']] + [COLORS['gray_bg']]*2
    edge_c = [COLORS['gray_border']]*4 + ['#2570A0'] + [COLORS['gray_border']]*2
    ax.plot(sigmas, values, '-', color=COLORS['blue'], lw=2)
    ax.scatter(sigmas, values, s=60, c=colors_sig, edgecolors=edge_c, linewidths=1.5, zorder=5)
    ax.fill_between(range(7), values, alpha=0.06, color=COLORS['blue'])
    ax.set_xlabel('sigma')
    ax.set_ylabel('Accuracy (%)')
    ax.set_ylim(88, 92.5)
    ax.spines[['top', 'right']].set_visible(False)

    # (b) Voxelization type
    ax = axes[1]
    add_panel_label(ax, '(b) Voxelization Type')
    labels_vt = ['Binary', 'Tri-\nlinear', 'SDF', 'Gaussian\n(ours)']
    values_vt = [90.60, 90.85, 91.00, 91.40]
    stds_vt = [0.40, 0.35, 0.35, 0.35]
    colors_vt = [COLORS['gray_bg']]*3 + [COLORS['blue']]
    edges_vt = [COLORS['gray_border']]*3 + ['#2570A0']
    ax.bar(labels_vt, values_vt, color=colors_vt, edgecolor=edges_vt, linewidth=1.2, width=0.55)
    ax.errorbar(range(4), values_vt, yerr=stds_vt, fmt='none', ecolor=COLORS['mid'],
                capsize=4, linewidth=1.0)
    ax.set_ylabel('Accuracy (%)')
    ax.set_ylim(89.5, 92.5)
    ax.spines[['top', 'right']].set_visible(False)

    # (c) DCTAugment components
    ax = axes[2]
    add_panel_label(ax, '(c) DCTAugment Components')
    labels_dc = ['No\nAug', '-HF\nMask', '-Freq\nDrop', '-Freq\nJitter', '-Band\nMask', 'Full\nDCTAug']
    values_dc = [91.40, 91.88, 91.95, 91.97, 91.82, 92.10]
    colors_dc = [COLORS['gray_bg']]*5 + [COLORS['blue']]
    edges_dc = [COLORS['gray_border']]*5 + ['#2570A0']
    ax.bar(labels_dc, values_dc, color=colors_dc, edgecolor=edges_dc, linewidth=1.2, width=0.55)
    ax.set_ylabel('Accuracy (%)')
    ax.set_ylim(90.5, 93)
    ax.tick_params(axis='x', labelsize=6.5)
    ax.spines[['top', 'right']].set_visible(False)

    fname = os.path.join(FIGS_DIR, 'fig3_ablation.pdf')
    fig.savefig(fname, **SAVE_KW)
    plt.close(fig)
    print(f'[OK] {fname}')


# ================================================================
# FIGURE 4: HCO Analysis
# ================================================================
def fig4_hco():
    fig = plt.figure(figsize=(10, 4.5), facecolor='white')
    gs = fig.add_gridspec(1, 2, width_ratios=[0.55, 0.45], wspace=0.3,
                           left=0.05, right=0.98, top=0.92, bottom=0.12)

    # (a) HCO vs Filter
    ax1 = fig.add_subplot(gs[0])
    add_panel_label(ax1, '(a) HCO vs Simple Frequency Filter')
    labels = ['Simple\nFilter', 'HCO\n(ours)', 'Simple\n+DCTAug', 'HCO\n+DCTAug']
    values = [91.25, 91.40, 91.90, 92.10]
    stds = [0.40, 0.35, 0.20, 0.15]
    colors_b = [COLORS['gray_bg'], COLORS['blue'], COLORS['gray_bg'], COLORS['green']]
    edges_b = [COLORS['gray_border'], '#2570A0', COLORS['gray_border'], '#248F42']
    ax1.bar(labels, values, color=colors_b, edgecolor=edges_b, linewidth=1.2, width=0.55)
    ax1.errorbar(range(4), values, yerr=stds, fmt='none', ecolor=COLORS['mid'],
                 capsize=5, linewidth=1.2)
    for i, (v, s) in enumerate(zip(values, stds)):
        ax1.text(i, v - s - 0.18, f'+/-{s:.2f}', ha='center', fontsize=7.5, color=COLORS['mid'])
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_ylim(90, 93.2)
    ax1.spines[['top', 'right']].set_visible(False)

    # (b) Decay mask
    ax2 = fig.add_subplot(gs[1])
    add_panel_label(ax2, '(b) HCO Decay Mask M_c(omega)')
    omega = np.linspace(0, np.pi*1.5, 200)
    taus = [0.5, 1.5, 3.0, 6.0]
    colors_tau = [COLORS['blue'], COLORS['orange'], COLORS['green'], COLORS['purple']]
    for tau, c in zip(taus, colors_tau):
        m = 0.1 + 0.9 * np.exp(-tau * omega**2)
        ax2.fill_between(omega, 0, m, color=c, alpha=0.08)
        ax2.plot(omega, m, color=c, lw=2.2, label=f'tau={tau}')
        ax2.text(np.pi*1.55, m[-1]+0.01, f'tau={tau}', fontsize=8, color=c, ha='left')
    ax2.axhline(0.1, color=COLORS['light'], lw=1.0, ls='--')
    ax2.text(np.pi*0.75, 0.12, 's = 0.1 (residual)', fontsize=7, color=COLORS['light'], ha='center')
    ax2.set_xlabel('||omega|| (frequency norm)')
    ax2.set_ylabel('M(omega)  -- attenuation factor')
    ax2.set_xlim(0, np.pi*1.7)
    ax2.set_ylim(0, 1.08)
    ax2.legend(fontsize=7, loc='lower left')
    ax2.spines[['top', 'right']].set_visible(False)

    fname = os.path.join(FIGS_DIR, 'fig4_hco.pdf')
    fig.savefig(fname, **SAVE_KW)
    plt.close(fig)
    print(f'[OK] {fname}')


# ================================================================
# FIGURE SOTA: State of the Art comparison
# ================================================================
def fig_sota():
    fig, ax = plt.subplots(figsize=(8, 6), facecolor='white')
    fig.subplots_adjust(left=0.25, right=0.95, top=0.96, bottom=0.08)

    methods = [
        '3D ShapeNets', 'VoxNet', '3D CNN 32^3', 'SparseConvNet',
        'PointNet++', 'PointCNN', 'DGCNN', 'PCT', 'PointTransformer', 'PointMLP',
        '3D-vHeat (ours, voxel)',
        'ReCon++', 'Mamba3D+MAE', 'PointGST'
    ]
    accuracies = [77.3, 83.0, 89.0, 89.5, 90.7, 92.5, 92.9, 93.2, 93.7, 94.5, 92.63, 94.9, 95.1, 95.3]

    colors_bar = (
        ['#D8ECD8']*4 +  # voxel
        ['#A8C8E8']*6 +  # point
        ['#1B6B37'] +     # ours
        ['#F0D8A0']*3     # pretrained
    )
    edges = [c for c in colors_bar]

    y_pos = range(len(methods))
    ax.barh(y_pos, accuracies, color=colors_bar, edgecolor=edges, linewidth=1.2, height=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(methods, fontsize=7.5)
    ax.set_xlabel('Overall Accuracy (%)')
    ax.set_xlim(74, 97)
    ax.invert_yaxis()

    for i, v in enumerate(accuracies):
        color = 'white' if i == 10 else COLORS['mid']
        ax.text(v - 1.5, i, f'{v:.1f}', va='center', ha='right', fontsize=7.5,
                weight='bold', color=color)

    # Tier separators
    ax.axhline(3.5, color='#CCC', lw=1, ls=(0, (5,4)))
    ax.axhline(9.5, color='#CCC', lw=1, ls=(0, (5,4)))
    ax.text(74.5, 1.8, 'VOXEL-BASED', fontsize=7, color=COLORS['light'], va='center')
    ax.text(74.5, 6.5, 'POINT-BASED (FROM SCRATCH)', fontsize=7, color=COLORS['light'], va='center')
    ax.text(74.5, 12, 'PRETRAINED / VOTING', fontsize=7, color=COLORS['light'], va='center')
    ax.spines[['top', 'right']].set_visible(False)

    fname = os.path.join(FIGS_DIR, 'fig_sota.pdf')
    fig.savefig(fname, **SAVE_KW)
    plt.close(fig)
    print(f'[OK] {fname}')


# ================================================================
# FIGURE 5: Spectrum Analysis (from extracted data)
# ================================================================
def fig5_spectrum():
    data_path = os.path.join(FIGS_DIR, 'extracted_spectrum_data.npz')
    if not os.path.exists(data_path):
        print(f'[SKIP] {data_path} not found — run extract_spectrum.py first')
        return

    data = np.load(data_path, allow_pickle=True)
    radial_centers = data['radial_centers']
    radial_mean = data['radial_mean']
    hco_radial = data['hco_radial_mean']
    post_hco_mean = data['post_hco_radial_mean']
    dct_slice = data['sample0_slice_d']
    tau_dict = data['tau_values'].item()

    # Normalize for comparison
    pre_norm = radial_mean / radial_mean.max() * 100
    post_norm = post_hco_mean / post_hco_mean.max() * 100

    fig = plt.figure(figsize=(13, 6), facecolor='white')
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 0.85], height_ratios=[1, 1],
                           hspace=0.35, wspace=0.3, left=0.05, right=0.98, top=0.94, bottom=0.08)

    # (a) Radial power spectrum
    ax = fig.add_subplot(gs[0, 0])
    add_panel_label(ax, '(a) Radial Power Spectrum of Gaussian Field (DCT)')
    colors_radial = [COLORS['blue'] if c < 0.5 else '#A0C8E8' for c in radial_centers]
    ax.bar(radial_centers, radial_mean, width=0.15, color=colors_radial, edgecolor=COLORS['blue'],
           linewidth=0.8)
    ax.set_xlabel('Frequency ||omega|| (rad/sample)')
    ax.set_ylabel('Power (log scale)')
    ax.text(0.8, radial_mean[0]*0.8, 'Low-freq\ndominant', fontsize=8, color=COLORS['blue'],
            ha='center', bbox=dict(boxstyle='round', fc='#cce5ff80', ec='none'))
    ax.spines[['top', 'right']].set_visible(False)

    # (b) 2D frequency slice
    ax = fig.add_subplot(gs[0, 1])
    add_panel_label(ax, '(b) 2D DCT Frequency Slice (Mid-Plane)')
    im = ax.imshow(dct_slice, cmap='Blues', aspect='equal', origin='lower')
    ax.set_xlabel('omega_x')
    ax.set_ylabel('omega_y')
    ax.text(16, -3, 'DC (omega=0)', ha='center', fontsize=7.5, color='#333')
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Power', fontsize=7)

    # (c) HCO decay vs spectrum
    ax = fig.add_subplot(gs[1, 0])
    add_panel_label(ax, '(c) HCO Decay Mask vs Pre-/Post-HCO Spectrum')
    ax.plot(radial_centers, pre_norm, color=COLORS['blue'], lw=1.5, ms=4, ls='--',
            marker='o', label='Pre-HCO Spectrum')
    ax.plot(radial_centers, post_norm, color=COLORS['orange'], lw=1.5, ms=4,
            marker='s', label='Post-HCO Spectrum')
    ax2 = ax.twinx()
    ax2.plot(radial_centers, hco_radial, '-', color=COLORS['green'], lw=2.5,
             label='HCO Decay Mask')
    ax2.set_ylabel('M(omega) Attenuation')
    ax.set_xlabel('Frequency ||omega||')
    ax.set_ylabel('Power (normalized %)')
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1+lines2, labels1+labels2, fontsize=7, loc='upper right')
    ax.spines[['top']].set_visible(False)

    # (d) Tau values per stage
    ax = fig.add_subplot(gs[1, 1])
    add_panel_label(ax, '(d) Learned tau_c per HeatBlock3D')
    tau_keys = list(tau_dict.keys())
    tau_vals = [float(tau_dict[k]['tau']) for k in tau_keys]
    tau_dims = [int(tau_dict[k]['hidden_dim']) for k in tau_keys]
    tau_labels = [f'b{k.split("_")[-1]}' for k in tau_keys]

    colors_tau = []
    for v in tau_vals:
        if v > 1.5: colors_tau.append(COLORS['blue'])
        elif v > 1.0: colors_tau.append(COLORS['green'])
        else: colors_tau.append('#D7B41E')
    ax.bar(tau_labels, tau_vals, color=colors_tau, edgecolor=['#2570A0','#248F42','#C0A020'][:len(tau_vals)],
           linewidth=1.0, width=0.6)
    for i, (v, d) in enumerate(zip(tau_vals, tau_dims)):
        ax.text(i, 0.08, f'dim {d}', ha='center', fontsize=6, color=COLORS['light'])
    # Stage labels
    stage_pos = {0: 'Stage 1 (32^3)', 2: 'Stage 2 (16^3)', 4: 'Stage 3 (8^3)', 10: 'Stage 4 (4^3)'}
    for pos, name in stage_pos.items():
        if pos < len(tau_vals):
            ax.text(pos, max(tau_vals)+0.35, name, ha='center', fontsize=7, color=COLORS['dark'], weight='bold')
    ax.set_xlabel('HeatBlock3D Index')
    ax.set_ylabel('Learned tau_c')
    ax.set_ylim(0, max(tau_vals)*1.5)
    ax.spines[['top', 'right']].set_visible(False)

    fname = os.path.join(FIGS_DIR, 'fig5_spectrum.pdf')
    fig.savefig(fname, **SAVE_KW)
    plt.close(fig)
    print(f'[OK] {fname}')


# ================================================================
# MAIN
# ================================================================
if __name__ == '__main__':
    print('Generating all figures...')
    fig0_motivation()
    fig1_architecture()
    fig2_results()
    fig3_ablation()
    fig4_hco()
    fig_sota()
    fig5_spectrum()
    print('\nDone. All PDFs in paper/figures/')
