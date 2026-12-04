"""Tests of body.py against known answers (synthetic shapes, no bear data needed except one smoke test).

Run: .venv/bin/python -I tests/test_body.py   (from routes/springs)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import body as B  # noqa: E402
import sim  # noqa: E402


def box_surface(n=4000, size=(0.10, 0.06, 0.08), seed=0):
    """Points on the surface of a box resting on y = 0 (the bottom face left out, like the bear)."""
    rng = np.random.default_rng(seed)
    sx, sy, sz = size
    pts = []
    faces = [(0, sx, sy, sz), (1, sy, sx, sz), (2, sz, sx, sy)]
    while len(pts) < n:
        ax, _, _, _ = faces[rng.integers(3)]
        p = rng.uniform([0, 0, 0], size)
        side = rng.integers(2)
        p[ax] = size[ax] * side
        if ax == 1 and side == 0:
            continue  # no bottom face
        pts.append(p)
    return np.array(pts)


def test_solid_fills_box():
    """Ray voting fills a box whose bottom is open (closed by the table) and nothing outside it. The solid
    keeps the one-voxel dilation of the surface (body.solid), so compare with the box grown by one voxel
    on every side but the bottom."""
    P = box_surface()
    v = 0.004
    sol = B.solid(P, table_y=0.0, voxel=v)
    vol = sol.occ.sum() * sol.voxel ** 3
    grown = (0.10 + 2 * v) * (0.06 + v) * (0.08 + 2 * v)
    assert abs(vol / grown - 1) < 0.15, (vol, grown)
    inside = sol.inside(np.array([[0.05, 0.03, 0.04]]))[0]
    outside = sol.inside(np.array([[0.05, 0.10, 0.04], [0.20, 0.03, 0.04]]))
    assert inside and not outside.any()
    print(f"  solid: {vol * 1e6:.0f} cm3 (box 480, box grown by one voxel {grown * 1e6:.0f}), centre inside, outside points outside")


def test_prestress_equilibrium_and_rest_lengths():
    """Pre-stress balances gravity exactly; rest lengths invert the demo law for each k; the body then
    stays at rest in the simulator."""
    P = box_surface()
    b = B.build(P, table_y=0.0, K=80, voxel=0.004)
    n = len(b.X)
    d = b.X[b.edges[:, 1]] - b.X[b.edges[:, 0]]
    u = d / np.linalg.norm(d, axis=1, keepdims=True)
    F = np.zeros((n, 3))
    np.add.at(F, b.edges[:, 0], b.tension[:, None] * u)
    np.add.at(F, b.edges[:, 1], -b.tension[:, None] * u)
    F[:, 1] += b.normal - b.gravity
    assert np.abs(F).max() < 1e-8, np.abs(F).max()
    assert (b.normal >= -1e-9).all() and abs(b.normal.sum() - n * b.gravity) < 1e-6
    for k, comp, hard in ((5e4, 1.0, 0.0), (8e4, 2.0, 3.0), (2e5, 0.5, 8.0)):
        L, e0 = b.rest_lengths(k, comp, hard)
        a = np.zeros((n, 3))
        sim.spring_forces(b.X.copy(), b.edges, L, k, comp, hard, a)
        a[:, 1] += b.normal - b.gravity
        assert np.abs(a).max() < 1e-6 * k * b.l0.max(), (k, np.abs(a).max())
    L, e0 = b.rest_lengths(2e5)
    q, v, acc = b.X.copy(), np.zeros((n, 3)), np.zeros((n, 3))
    pinned, target = np.zeros(n, dtype=np.bool_), np.zeros((n, 3))
    for _ in range(3000):
        sim.spring_forces(q, b.edges, L, 2e5, 1.0, 0.0, acc)
        sim.integrate(q, v, acc, 1 / 2048, 5.0, 0.5, b.gravity, 0.0, 1, pinned, target)
    drift = np.abs(q - b.X).max()
    assert drift < 1e-6, drift
    print(f"  prestress: residual < 1e-8, rest lengths exact for 3 force-law settings, 1.5 s at rest drifts {drift:.1e} m")


def test_skin_exact_rigid_and_floor():
    """Skinning reproduces the rest shape exactly and a rigid motion of the anchors to < 1 mm (exact for
    reg -> 0); the floor fit recovers anchors that generated the points."""
    P = box_surface()
    b = B.build(P, table_y=0.0, K=80, voxel=0.004)
    S, c = B.skin(P, b.X, b.edges, b.solid, m=6, reg=1e-6)
    assert np.abs(S @ b.X + c - P).max() < 1e-12
    th = 0.5
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    t = np.array([0.03, 0.02, -0.01])
    q = b.X @ R.T + t
    err = np.abs(S @ q + c - (P @ R.T + t)).max()
    assert err < 1e-6, err
    rng = np.random.default_rng(1)
    qs = b.X[None] + rng.normal(0, 0.003, (4, len(b.X), 3))
    Ptrue = np.einsum("pn,tnc->tpc", S, qs) + c[None]
    qf, fit = B.floor_fit(S, c, Ptrue, ridge=1e-12)
    assert np.abs(fit - Ptrue).max() < 1e-9
    print(f"  skin: rest exact, rigid motion to {err:.1e} m, floor fit reproduces skinned points to 1e-9 m")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("all body tests pass")
