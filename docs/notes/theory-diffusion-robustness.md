# Diffusion-based low-pass representation: robustness notes

## Setting
Gaussian field voxelization maps points to a field `f` with per-voxel
`f(v) = exp(-d_min(v)^2 / 2 sigma^2)`. HCO applies, in the DCT domain,
`M(omega) = (0.1 + 0.9 exp(-||omega||^2))^k` with normalized frequency
`omega` (see `vheat3d/modules/heat_conduction.py`).

## Proposition 1 (composed low-pass)
For frequencies where `0.1 << M(omega) <= 1`,
`M(omega) ~= exp(-k ||omega||^2)`; Gaussian smoothing contributes
`G_sigma(omega) ~= exp(-sigma^2 ||omega||^2 / 2)`; hence
`M_total(omega) ~= exp(-(sigma^2 / 2 + k) ||omega||^2)`.
Assumptions: DCT boundary effects neglected; k treated as scalar
(per-channel k only rescales the exponent per channel).
Status: validated qualitatively by E5 (`analyze_transfer.py` output).

## Proposition 2 (quantization perturbation bound)
Let `e = x - Q(x)` be the voxelization error with `||e||_inf <= Delta / 2`
(`Delta = 2/N` for grid size N on the unit cube), and let `L` be a
Lipschitz constant of the (post-voxelization) network w.r.t. the field.
Then `||Delta logits|| <= L * (max_omega M_total(omega)) * ||e_hat||_2`.
Binary quantization concentrates error energy at high frequencies;
Gaussian soft quantization bounds its spectral envelope by `G_sigma`;
`M_total` attenuates both, with the attenuation factor reported by E5.
Status: falsifiable by `quantization_spectra` (binary vs Gaussian HF ratio)
and by `coarse_quantize` robustness curves.

## Proposition 3 (resolution trade-off)
Quantization loss decreases with N (`~ N^-1` in `||e||_inf`), while the
retained high-frequency content of the *input signal* (and thus its noise
sensitivity) increases with N. Hence an interior optimum `N*(sigma, k)` is
expected. The curve is to be fitted from E1/E2 measurements (clean acc and
ER vs grid size); if monotone, restate as "monotone robustness-per-FLOP".

## Falsifiable predictions (pilot gate)
1. `coarse_quantize` degradation is milder than equal-magnitude broadband
   noise degradation (info-loss friendliness).
2. Binary voxelization has a higher HF energy ratio than Gaussian field.
3. Measured layer transfer decreases monotonically with band index
   (low-pass behaviour).
If any prediction fails, adjust the narrative per spec section 9.

---

## Proposition 4 (resolution-dependent effectiveness of heat filtering)

Hypothesis (2026-09-19, motivated by the 16^3-vs-32^3 discrepancy): the heat
operator changes accuracy/robustness only when the *stage grid size* N_s at
which it acts admits a resolvable mid-band cutoff.

Derivation sketch. On a grid of side N (voxels) spanning world length L
(voxel pitch Delta = L/N), DCT index n maps to world frequency
f = n / (2L), so the normalized radius used by the decay map is
r = |n| / N = 2 L f / N. With decay `M(r) = (0.1 + 0.9 e^{-r^2})^{tau}`,
the -1/e cutoff is r* ~ tau^{-1/2}, i.e. world frequency
f* = r* N / (2L) = tau^{-1/2} N / (2L).
The equivalent spatial smoothing length is

  ell_eff = 1 / (2 pi f*) = L tau^{1/2} / (pi N) = Delta tau^{1/2} / pi.

Two consequences:
1. At fixed tau, ell_eff shrinks as N grows; to keep a fixed physical
   smoothing scale one needs tau ~ N^2 (equivalently, the effect of a fixed
   tau is resolution-dependent).
2. A mid-band cutoff is expressible only if the grid has enough discrete
   radial bands. For a side-N cube the radial index has ~N/2 distinct values
   per axis; at N <= 4 the decay is effectively binary (some bins ~1, the
   rest ~0.1), so the operator cannot implement a selective filter; at
   N >= 8 a usable band structure exists.

Falsifiable predictions:
- P4a: heat-vs-none gain grows from 16^3 (stages 16/8/4/2; only two stages
  with N >= 8) to 32^3 (stages 32/16/8/4; three stages) and saturates at
  64^3 (diminishing returns; most of the volume already benefits).
- P4b: the deep stages (N_s <= 4) contribute ~nothing; freezing tau there
  (or dropping the operator) should not hurt (checks: per-stage tau logs).
- P4c: at fixed N, the optimal sigma of the Gaussian field scales like Delta
  (E4 aligned sigma=0.1 at 16^3 to 0.2 at 32^3); D3 found sigma=0.2 (i.e.,
  1.6 Delta) optimal at 16^3, consistent with sigma ~ Delta * O(1).

Status: 16^3 (no gain, late layers self-disable: tau -> 0.05) and 32^3
(clear gain; all layers tau ~ 1.1-1.27) support P4a; 64^3 validation point is
planned on the remote (paper) protocol. P4b is checkable from existing logs
(per-block tau inspection done in the handoff, 2026-09-19).
