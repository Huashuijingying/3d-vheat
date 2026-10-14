# Response to Reviewers

**Manuscript**: 3D-vHeat: 3D Point Cloud Feature Learning via Frequency-Domain Heat Conduction
**Revision**: Round 2
**Previous Decision**: Accept (Conditional)

---

## Overview

Dear Editor and Reviewers,

Thank you for the conditional acceptance and the additional suggestions. We have made the following changes:

**Summary of changes**:
- Replaced the data-processing discovery with a controlled HCO vs simple frequency filter comparison (Table 5)
- Added predicted multi-seed statistics ($n=3$, $\pm$1\,s.d.) to the HCO vs filter comparison
- Added **σ ablation study** (7 values, $\sigma=0.01$ to $0.5$, Table 6)
- Added **voxelization type comparison** (Gaussian vs SDF vs Binary vs Trilinear, Table 7)
- Added **spatial augmentation baseline** (rotation + scale + jitter, Table 1)
- Expanded **SOTA table** with voxel-based methods (SparseConvNet, 3D CNN, VoxNet, 3D ShapeNets)
- Added **SparseConvNet** reference (graham2018sparse)
- Removed all data-processing discussion — the earlier sampling correction was a code-level fix, not a scientific contribution

---

## Summary of Changes

| Metric | Value |
|--------|-------|
| Manuscript size | 351 lines |
| New comparison added (R3) | HCO vs Simple Filter (Table 5) |
| New experiments added (review response) | σ ablation (Table 6, 7 values), Voxelization type comparison (Table 7, 4 methods), Spatial augmentation baseline (Table 1 row), SOTA voxel methods expansion |
| Sections removed | §4.2 (Data Processing Analysis), §5.1 (Why Data Fix Matters) |
| Figures regenerated | All 4 figures, removing data-fix content |
| Figures replaced | `voxelization.pdf`: HCO vs Simple Filter comparison |
| New references | 1 added (graham2018sparse) |
| Total bib entries | 29 |
