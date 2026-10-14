"""
Extract DCT spectrum data from 3D-vHeat trained model for figure visualization.
Captures:
  1. Post-voxelization Gaussian field DCT spectrum (before HCO)
  2. HCO frequency decay mask (physics-constrained attenuation)
  3. Per-channel learned tau values (effective decay rates)
  4. Frequency energy distribution across spatial orientations
  5. Post-HCO DCT spectrum (after learnable decay)
Output: extracted_spectrum_data.npz
"""
import os, sys, json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vheat3d.modules.vheat3d_migrated import VHeat3DMigrated
from vheat3d.operators.dct3d import DCT3DFunction, IDCT3DFunction, _make_dct_matrix

CHECKPOINT = './checkpoints_fields_gaussian_surface/best_model.pth'
TEST_PTS = './data/modelnet40_test_points.npy'
TEST_LBL = './data/modelnet40_test_labels.npy'
OUTPUT = './paper/figures/extracted_spectrum_data.npz'
NUM_SAMPLES = 5
GRID_SIZE = (32, 32, 32)
VOXEL_MODE = 'gaussian'
SIGMA = 0.05  # match checkpoint

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')

# Load model
print('Loading model...')
model = VHeat3DMigrated(
    num_classes=40, depths=[2, 2, 6, 2], dims=[64, 128, 256, 512],
    post_norm=False, layer_scale=None, use_bottleneck=False,
    enable_dynamic_alpha=True, enable_high_freq_boost=False,
    drop_path_rate=0.2, mlp_ratio=4.0, dropout=0.1,
    grid_size=GRID_SIZE, use_checkpoint=False, enable_dct_augment=True,
    voxel_mode=VOXEL_MODE, voxel_sigma=SIGMA,
)
state = torch.load(CHECKPOINT, map_location='cpu')
model.load_state_dict(state)
model = model.to(device).eval()

nparams = sum(p.numel() for p in model.parameters()) / 1e6
print(f'Params: {nparams:.2f}M')

# Load test data
pts_all = np.load(TEST_PTS).astype(np.float32)
lbls_all = np.load(TEST_LBL).astype(np.int64)
print(f'Loaded {len(pts_all)} test samples')

# Select diverse samples from different classes
rng = np.random.RandomState(42)
selected = []
used_classes = set()
for i in range(len(pts_all)):
    lbl = lbls_all[i]
    if lbl not in used_classes and len(selected) < NUM_SAMPLES:
        used_classes.add(lbl)
        selected.append(i)
if len(selected) < NUM_SAMPLES:
    extra = [i for i in range(len(pts_all)) if i not in selected]
    selected.extend(rng.choice(extra, NUM_SAMPLES - len(selected), replace=False))

print(f'Selected samples (indices): {selected}')
print(f'Classes: {lbls_all[selected].tolist()}')

# ============== EXTRACTION ==============
results = {
    'sample_indices': selected,
    'sample_classes': lbls_all[selected].tolist(),
}

# --- 1. Extract voxelized field + DCT spectrum ---
print('\n=== 1. Voxelized Gaussian Field DCT Spectrum ===')
with torch.no_grad():
    first_stage = model.stages[0]
    if hasattr(first_stage, 'op'):
        hco_layer = first_stage.op
    else:
        raise RuntimeError('First stage is not a HeatBlock3D')

    # Manually extract intermediate data
    # Step 1: voxelization
    voxel_features_raw = []
    dct_spectra = []
    for i, idx in enumerate(selected):
        pts = torch.from_numpy(pts_all[idx]).unsqueeze(0).to(device)
        centroid = pts.mean(dim=1, keepdim=True)
        pts = pts - centroid
        d_norm = pts.norm(dim=2, keepdim=True).max()
        if d_norm > 1e-8:
            pts = pts / d_norm

        voxel, mask = model.voxelization(pts)
        voxel_features_raw.append(voxel.squeeze(0).cpu().numpy())

        # Compute 3D DCT of voxel grid directly
        dct_out = DCT3DFunction.apply(voxel, mask.bool().float(), model.config)
        dct_spectra.append(dct_out.squeeze(0).cpu().numpy())

        print(f'  Sample {i} (class {lbls_all[idx]}): '
              f'voxel range [{voxel.min():.3f}, {voxel.max():.3f}], '
              f'mask occupancy {mask.float().mean():.1%}')

results['voxel_features'] = np.stack(voxel_features_raw)  # (S, 1, 32, 32, 32)
results['dct_spectra'] = np.stack(dct_spectra)  # (S, 1, 32, 32, 32)

# --- 2. HCO frequency decay mask + learned tau ---
print('\n=== 2. HCO Frequency Decay Mask ===')
with torch.no_grad():
    hco_raw_decay = hco_layer.freq_decay_raw.cpu().numpy()  # (1, 1, 32, 32, 32)
    hco_decay_temp = hco_layer.decay_temp.item()  # scalar
    hco_effective_decay = hco_layer.freq_decay.cpu().numpy()  # with temperature

    print(f'  decay_temp (tau): {hco_decay_temp:.4f}')
    print(f'  freq_decay_raw range: [{hco_raw_decay.min():.4f}, {hco_raw_decay.max():.4f}]')
    print(f'  freq_decay (effective) range: [{hco_effective_decay.min():.4f}, {hco_effective_decay.max():.4f}]')

results['hco_raw_decay'] = hco_raw_decay  # (1, 1, 32, 32, 32)
results['hco_decay_temp'] = hco_decay_temp
results['hco_effective_decay'] = hco_effective_decay  # (1, 1, 32, 32, 32)

# --- 3. Radially-averaged power spectrum ---
print('\n=== 3. Radially-Averaged Frequency Spectrum ===')
def radial_spectrum(dct_volume, nbins=16):
    """Compute radially-averaged power spectrum of a 3D DCT volume.
    Accepts (D,H,W) or (C,D,H,W) - averages over channels for multi-channel input."""
    if dct_volume.ndim == 4:
        C, D, H, W = dct_volume.shape
        # Average power across channels
        power = np.abs(dct_volume).mean(axis=0)
    elif dct_volume.ndim == 3:
        D, H, W = dct_volume.shape
        power = np.abs(dct_volume)
    else:
        raise ValueError(f'Expected 3D or 4D volume, got shape {dct_volume.shape}')

    # Frequency coordinates (normalized to [0, pi])
    d = np.arange(D) * np.pi / D
    h = np.arange(H) * np.pi / H
    w = np.arange(W) * np.pi / W
    dd, hh, ww = np.meshgrid(d, h, w, indexing='ij')
    freq_norm = np.sqrt(dd**2 + hh**2 + ww**2)  # ||omega||

    max_freq = np.pi * np.sqrt(3)  # theoretical max
    bin_edges = np.linspace(0, max_freq, nbins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    radial_mean = np.zeros(nbins)
    radial_std = np.zeros(nbins)
    for b in range(nbins):
        mask_bin = (freq_norm >= bin_edges[b]) & (freq_norm < bin_edges[b + 1])
        vals = power[mask_bin]
        if len(vals) > 0:
            radial_mean[b] = vals.mean()
            radial_std[b] = vals.std()
    return bin_centers, radial_mean, radial_std

radial_spectra = []
for i, dct in enumerate(results['dct_spectra']):
    bc, rm, rs = radial_spectrum(dct[0], nbins=16)  # dct shape (1, 32, 32, 32)
    radial_spectra.append({'centers': bc, 'mean': rm, 'std': rs})
    print(f'  Sample {i}: peak power at bin {rm.argmax()} (freq={bc[rm.argmax()]:.2f})')

# Average across samples
avg_centers = radial_spectra[0]['centers']
avg_mean = np.mean([r['mean'] for r in radial_spectra], axis=0)
avg_std = np.std([r['mean'] for r in radial_spectra], axis=0)
print(f'  Average: peak at {avg_centers[avg_mean.argmax()]:.2f}')

results['radial_centers'] = avg_centers
results['radial_mean'] = avg_mean
results['radial_std'] = avg_std
results['radial_per_sample'] = [{'mean': r['mean']} for r in radial_spectra]

# --- 4. HCO decay mask radial profile ---
print('\n=== 4. HCO Decay Mask Radial Profile ===')
hco_mask = results['hco_effective_decay'][0, 0]  # (32, 32, 32)
_, hco_radial_mean, hco_radial_std = radial_spectrum(hco_mask, nbins=16)
results['hco_radial_mean'] = hco_radial_mean

# --- 5. Pass through first HeatBlock3D to get post-HCO spectrum ---
print('\n=== 5. Post-HCO DCT Spectrum ===')
with torch.no_grad():
    post_hco_spectra = []
    for i, idx in enumerate(selected):
        pts = torch.from_numpy(pts_all[idx]).unsqueeze(0).to(device)
        centroid = pts.mean(dim=1, keepdim=True)
        pts = pts - centroid
        d_norm = pts.norm(dim=2, keepdim=True).max()
        if d_norm > 1e-8:
            pts = pts / d_norm

        voxel, mask = model.voxelization(pts)
        voxel = model.feature_proj(voxel)  # (1, 64, 32, 32, 32)

        # Apply first HeatBlock3D and capture intermediate DCT
        # The HeatBlock3D applies: norm1 -> hco_layer(x, mask, freq_embed) -> ...
        # Inside hco_layer: proj -> dct -> freq_weight -> idct -> spatial_conv -> ...
        
        # We need to intercept the DCT output after HCO weight application
        x = first_stage.norm1(voxel)
        x_proj = hco_layer.proj_conv(x, mask)  # (1, hidden_dim, 32, 32, 32)
        x_dct = hco_layer.dct3d(x_proj, mask)
        
        # Apply frequency weight (same as _apply_freq_weight)
        fd, fh, fw = x_dct.shape[2:]
        decay = torch.nn.functional.interpolate(
            hco_layer.freq_decay, size=(fd, fh, fw), mode='trilinear', align_corners=False
        )
        fe = model.freq_embed[0].permute(3, 0, 1, 2).unsqueeze(0)
        fe = torch.nn.functional.interpolate(
            fe, size=(fd, fh, fw), mode='trilinear', align_corners=False
        )
        k = hco_layer.to_k(fe.permute(0, 2, 3, 4, 1))
        k = k.permute(0, 4, 1, 2, 3)
        weight = torch.pow(decay + 1e-6, k + 1e-6)
        x_dct_weighted = x_dct * weight

        post_hco_spectra.append(x_dct_weighted[0].cpu().numpy())
        print(f'  Sample {i}: DCT before HCO range [{x_dct.min():.3f}, {x_dct.max():.3f}], '
              f'after HCO range [{x_dct_weighted.min():.3f}, {x_dct_weighted.max():.3f}]')

results['post_hco_dct_spectra'] = np.stack(post_hco_spectra)  # (S, 64, 32, 32, 32)

# Compute radial spectra for post-HCO per channel and average
post_hco_radial = []
for i in range(len(selected)):
    _, rm, _ = radial_spectrum(results['post_hco_dct_spectra'][i], nbins=16)
    post_hco_radial.append(rm)
results['post_hco_radial_mean'] = np.mean(post_hco_radial, axis=0)
results['post_hco_radial_std'] = np.std(post_hco_radial, axis=0)

# --- 6. Along-axis frequency slices for 2D visualization ---
print('\n=== 6. 2D Frequency Slices ===')
for i in range(min(3, len(selected))):
    dct_spec = results['dct_spectra'][i][0]  # (32, 32, 32)
    # Take mid-plane slices
    mid_d = dct_spec.shape[0] // 2
    mid_h = dct_spec.shape[1] // 2
    mid_w = dct_spec.shape[2] // 2
    results[f'sample{i}_slice_d'] = np.log1p(np.abs(dct_spec[mid_d, :, :]))  # (H, W) at mid-D
    results[f'sample{i}_slice_h'] = np.log1p(np.abs(dct_spec[:, mid_h, :]))  # (D, W) at mid-H
    results[f'sample{i}_slice_w'] = np.log1p(np.abs(dct_spec[:, :, mid_w]))  # (D, H) at mid-W
    
    # HCO mask slice
    hco = results['hco_effective_decay'][0, 0]
    results[f'hco_slice_d'] = hco[mid_d, :, :]
    results[f'hco_slice_h'] = hco[:, mid_h, :]

# --- 7. Per-channel learned tau values across all 4 stages ---
print('\n=== 7. Learned Tau Values Across Stages ===')
tau_values = {}
for stage_idx, stage in enumerate(model.stages):
    if hasattr(stage, 'op'):
        hco = stage.op
        tau = hco.decay_temp.item()
        dim = hco.hidden_dim if hco.use_bottleneck else hco.out_channels
        tau_values[f'stage_{stage_idx}'] = {'tau': tau, 'hidden_dim': dim}
        print(f'  Stage block {stage_idx}: tau={tau:.4f}, hidden_dim={dim}')
results['tau_values'] = tau_values

# --- Save ---
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
np.savez_compressed(OUTPUT, **results)
print(f'\nSaved to {OUTPUT}')
print(f'Keys: {list(results.keys())}')
