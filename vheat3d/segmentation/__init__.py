"""vheat3d.segmentation：ShapeNetPart 分割扩展（线 B）。"""

from .head import (
    SegmentationHead,
    SegmentationHeadV2,
    VHeat3DSegmentation,
    VHeat3DSegmentationV2,
    points_to_grid_coords,
    sample_voxel_logits,
)
from .loss import (
    SegmentationLoss,
    class_frequencies,
    boundary_flags,
    inverse_frequency_weights,
    pointwise_weighted_ce,
)

__all__ = [
    "SegmentationHead",
    "SegmentationHeadV2",
    "VHeat3DSegmentation",
    "VHeat3DSegmentationV2",
    "points_to_grid_coords",
    "sample_voxel_logits",
    "SegmentationLoss",
    "class_frequencies",
    "boundary_flags",
    "inverse_frequency_weights",
    "pointwise_weighted_ce",
]
