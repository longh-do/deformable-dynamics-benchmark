"""Augmentation of one object cloud for the autoencoder: turn it about the vertical axis and move it on the table.

The grid frame has z up, so heights (table plane, gravity) are left alone. A voxel model does not get rotations and
shifts for free, and S5 feeds the dynamics rotated and shifted copies of the training segments, which the autoencoder
then has to encode as well as it encodes the recorded pose.
"""
import math

import torch

from . import grid


def rotate_shift(xyz, margin=0.02, generator=None):
    """xyz (N, 3) metres, grid frame -> the same cloud rotated by a random angle about the vertical axis through its
    centre and shifted horizontally to a random place where it stays at least `margin` inside the grid.
    Returns (new xyz, angle in radians, the 2-vector the centre moved by)."""
    lo = torch.as_tensor(grid.LO[:2], dtype=xyz.dtype, device=xyz.device) + margin
    hi = torch.as_tensor(grid.HI[:2], dtype=xyz.dtype, device=xyz.device) - margin
    u = torch.rand(3, generator=generator, device="cpu").to(xyz.device, xyz.dtype)
    angle = (u[0] * 2 - 1) * math.pi
    c, s = torch.cos(angle), torch.sin(angle)
    centre = xyz[:, :2].mean(0)
    rel = xyz[:, :2] - centre
    rel = torch.stack([c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]], 1)
    c_lo, c_hi = lo - rel.min(0).values, hi - rel.max(0).values  # where the centre may go
    new_centre = torch.where(c_hi > c_lo, c_lo + u[1:] * (c_hi - c_lo), 0.5 * (c_lo + c_hi))
    return torch.cat([rel + new_centre, xyz[:, 2:]], 1), float(angle), new_centre - centre
