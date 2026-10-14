import sys, os
sys.path.insert(0, os.getcwd())
import torch
from vheat3d.segmentation.loss import boundary_flags, pointwise_weighted_ce


def make_two_plane_cloud(n_per_side=16):
    """构造两个空间平面（左右各一块），左块标签 1、右块标签 2。"""
    left = torch.rand(1, n_per_side, 3) * torch.tensor([0.4, 1.0, 1.0])
    right = torch.rand(1, n_per_side, 3) * torch.tensor([0.4, 1.0, 1.0]) + torch.tensor([0.6, 0.0, 0.0])
    pts = torch.cat([left, right], dim=1)
    lbl = torch.cat([torch.ones(1, n_per_side, dtype=torch.long),
                     torch.full((1, n_per_side), 2, dtype=torch.long)], dim=1)
    return pts, lbl


class TestBoundaryFlags:
    def test_interior_points_are_not_boundary(self):
        pts, lbl = make_two_plane_cloud()
        # 只取右块远离边界的点
        pts_r = pts[:, 16:]
        lbl_r = lbl[:, 16:]
        flags = boundary_flags(pts_r, lbl_r, k=4, thresh=0.25)
        assert flags.shape == (1, 16)
        assert flags.sum() == 0, '同标签簇内部点不应被判为边界'

    def test_boundary_point_detected_between_two_labels(self):
        pts, lbl = make_two_plane_cloud()
        # 在交界处放一个点：坐标位于两块之间，强制它的标签与任一侧不同
        bpt = torch.tensor([[[0.5, 0.5, 0.5]]])
        blb = torch.tensor([[5]])
        pts_j = torch.cat([pts, bpt], dim=1)
        lbl_j = torch.cat([lbl, blb], dim=1)
        flags = boundary_flags(pts_j, lbl_j, k=8, thresh=0.25)
        assert flags[0, -1].item() == 1.0, '异标签邻域占比高的点应被判为边界'

    def test_finite_and_dtype(self):
        pts, lbl = make_two_plane_cloud()
        flags = boundary_flags(pts, lbl, k=4)
        assert torch.isfinite(flags).all()
        assert flags.dtype == torch.float32


class TestPointwiseWeightedCE:
    def test_uniform_weight_matches_standard_ce(self):
        torch.manual_seed(0)
        logits = torch.randn(2, 100, 50)
        lbl = torch.randint(0, 50, (2, 100))
        w = torch.ones(50)
        pt_w = torch.ones(2, 100)
        a = pointwise_weighted_ce(logits, lbl, w, pt_w)
        b = torch.nn.functional.cross_entropy(logits.reshape(-1, 50), lbl.reshape(-1), weight=w)
        assert abs(a.item() - b.item()) < 1e-5

    def test_higher_point_weight_pulls_loss_up(self):
        torch.manual_seed(0)
        logits = torch.randn(1, 10, 50)
        lbl = torch.zeros(1, 10, dtype=torch.long)
        w = torch.ones(50)
        lo = pointwise_weighted_ce(logits, lbl, w, torch.ones(1, 10))
        hi = pointwise_weighted_ce(logits, lbl, w,
                                   torch.cat([torch.full((1, 5), 4.0), torch.ones(1, 5)]))
        assert hi.item() > lo.item()
