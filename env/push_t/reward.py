"""Push-T coverage reward (the standard one, from Diffusion Policy), batched in torch.

    coverage = area(T ∩ goal T) / area(goal T)
    reward   = min(coverage / 0.95, 1)        success: coverage >= 0.95

(ManiSkill's PushT-v1 computes the same coverage on a 64x64 "pseudo render" and calls >= 0.90
success; see PushTEnv.pseudo_render_intersection.) Here the coverage is the fraction of a fine
grid of points inside the goal T that also lie inside the T, so it works for any batch of
(imagined) poses, e.g. MPC candidates.

Poses are (x, y, yaw) of the T body frame in the world. The body frame is ManiSkill's: origin at
the T's center of mass, crossbar along x at negative y, stem towards +y.
"""

from __future__ import annotations

import torch

DP_SUCCESS_COVERAGE = 0.95  # Diffusion Policy's success threshold
MANISKILL_SUCCESS_COVERAGE = 0.90  # PushT-v1's

# T = two boxes in the body frame, (x_min, x_max, y_min, y_max), m. ManiSkill builds the crossbar
# 0.2 x 0.05 and the stem 0.05 x 0.15 and puts the origin at the center of mass (0, 0.0375 above
# the crossbar's center).
_COM_Y = 0.0375
TEE_BOXES = (
    (-0.100, 0.100, -0.025 - _COM_Y, 0.025 - _COM_Y),  # crossbar
    (-0.025, 0.025, 0.025 - _COM_Y, 0.175 - _COM_Y),  # stem
)
# keypoints for a smooth distance between poses: the T's 8 outer corners
TEE_KEYPOINTS = torch.tensor([
    [-0.100, -0.0625], [0.100, -0.0625], [0.100, -0.0125], [0.025, -0.0125],
    [0.025, 0.1375], [-0.025, 0.1375], [-0.025, -0.0125], [-0.100, -0.0125],
])


def tee_grid(spacing=0.004):
    """Points filling the T (body frame), (P, 2): the centers of a `spacing` grid."""
    pts = []
    for x0, x1, y0, y1 in TEE_BOXES:
        xs = torch.arange(x0 + spacing / 2, x1, spacing)
        ys = torch.arange(y0 + spacing / 2, y1, spacing)
        pts.append(torch.stack(torch.meshgrid(xs, ys, indexing="ij"), -1).reshape(-1, 2))
    return torch.cat(pts)


def inside_tee(pts):
    """pts (..., 2) in the body frame -> (...) bool."""
    x, y = pts[..., 0], pts[..., 1]
    out = torch.zeros_like(x, dtype=torch.bool)
    for x0, x1, y0, y1 in TEE_BOXES:
        out |= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    return out


def _rot(yaw):
    c, s = yaw.cos(), yaw.sin()
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)  # (..., 2, 2)


def body_to_world(pts, pose):
    """pts (P, 2) body frame, pose (B, 3) -> (B, P, 2)."""
    return pts @ _rot(pose[:, 2]).transpose(-1, -2) + pose[:, None, :2]


_GRID = {}


def coverage(pose, goal_pose, spacing=0.004):
    """Fraction of the goal T covered by the T. pose, goal_pose (B, 3) -> (B,)."""
    key = (spacing, pose.device)
    if key not in _GRID:
        _GRID[key] = tee_grid(spacing).to(pose.device)
    goal_pts = body_to_world(_GRID[key], goal_pose)  # (B, P, 2) world
    rel = goal_pts - pose[:, None, :2]
    in_body = rel @ _rot(pose[:, 2])  # world -> T body frame (R^T applied to row vectors)
    return inside_tee(in_body).float().mean(-1)


def keypoint_distance(pose, goal_pose):
    """Mean distance (m) between the T's corners at `pose` and at `goal_pose`, (B,)."""
    kp = TEE_KEYPOINTS.to(pose.device)
    return (body_to_world(kp, pose) - body_to_world(kp, goal_pose)).norm(dim=-1).mean(-1)


def tee_reward(pose, goal_pose):
    """Diffusion Policy's Push-T reward and success. -> reward (B,), success (B,) bool, coverage (B,)."""
    cov = coverage(pose, goal_pose)
    return (cov / DP_SUCCESS_COVERAGE).clamp(max=1.0), cov >= DP_SUCCESS_COVERAGE, cov


def yaw_from_quat(q):
    """wxyz quaternions of z rotations (B, 4) -> yaw (B,)."""
    return 2 * torch.atan2(q[:, 3], q[:, 0])
