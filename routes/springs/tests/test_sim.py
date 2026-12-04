"""Tests of sim.py against a line-by-line transcription of the demo's JavaScript (`class Body`).

Run: .venv/bin/python -I tests/test_sim.py   (from routes/springs)
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sim  # noqa: E402


def js_forces(q, L, edges, p):
    """`forces()` from live_demo.html (stretch springs only), q flat (3n,)."""
    a = np.zeros_like(q)
    k = p["k"]
    for i in range(len(L)):
        u, v = 3 * edges[2 * i], 3 * edges[2 * i + 1]
        x, y, z = q[v] - q[u], q[v + 1] - q[u + 1], q[v + 2] - q[u + 2]
        l = math.sqrt(x * x + y * y + z * z)
        e = l / L[i] - 1
        g = min(.25, max(0, e))
        ex = max(0, e - .25)
        f = k * ((p["compression"] if e < 0 else 1) * e + p["hardening"] * (g * g + .5 * ex)) * L[i] / max(l, 1e-12)
        x *= f
        y *= f
        z *= f
        a[u] += x
        a[u + 1] += y
        a[u + 2] += z
        a[v] -= x
        a[v + 1] -= y
        a[v + 2] -= z
    return a


def js_step(q, v, L, edges, p, h, pins):
    """`step(h, pins)` from live_demo.html (z up), in place."""
    a = js_forces(q, L, edges, p)
    d = math.exp(-p["drag"] * h)
    for i in range(len(q) // 3):
        j = i * 3
        x, y, z = q[j], q[j + 1], q[j + 2]
        at = pins.get(i)
        if at is not None:
            for k in range(3):
                v[j + k] = (at[k] - q[j + k]) / h
                q[j + k] = at[k]
        else:
            v[j] = d * v[j] + a[j] * h
            v[j + 1] = d * v[j + 1] + a[j + 1] * h
            v[j + 2] = d * v[j + 2] + (a[j + 2] - p["gravity"]) * h
            q[j] = x + h * v[j]
            q[j + 1] = y + h * v[j + 1]
            q[j + 2] = z + h * v[j + 2]
            if q[j + 2] < p["table"]:
                f = max(0, 1 - p["mu"] * max(0, -v[j + 2]) / max(1e-12, math.hypot(v[j], v[j + 1])))
                v[j] *= f
                v[j + 1] *= f
                v[j + 2] = 0
                q[j] = x + h * v[j]
                q[j + 1] = y + h * v[j + 1]
                q[j + 2] = p["table"]


def random_body(rng, n=40):
    X = rng.uniform(-0.05, 0.05, (n, 3))
    X[:, 2] += 0.03
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if np.linalg.norm(X[i] - X[j]) < 0.04]
    edges = np.array(edges, dtype=np.int32)
    L = np.linalg.norm(X[edges[:, 1]] - X[edges[:, 0]], axis=1) * rng.uniform(0.8, 1.2, len(edges))
    return X, edges, L


def test_matches_js_rope_and_cloth_params():
    """Numba kernels (up = z) reproduce the JS step for both fitted demo parameter sets, with pins,
    table contact and friction, to round-off."""
    rng = np.random.default_rng(0)
    demo = {  # the `p` records of live_demo.html
        "cloth": dict(k=22394.46081432094, mu=0.642451277255251, drag=5.036199648604779, compression=1.0, hardening=0.0,
                      gravity=9.81, table=0.0),
        "rope": dict(k=13466.114175574776, mu=0.07524184105282233, drag=0.68259835360427, compression=1.0,
                     hardening=4.469399112862979, gravity=9.81, table=0.000800382242313882),
        "soft": dict(k=3000.0, mu=0.3, drag=2.0, compression=0.4, hardening=2.0, gravity=9.81, table=0.0),
    }
    h = 1 / 512
    for name, p in demo.items():
        X, edges, L = random_body(rng)
        n = len(X)
        q_js, v_js = X.reshape(-1).copy(), np.zeros(3 * n)
        q_nb, v_nb, a_nb = X.copy(), np.zeros((n, 3)), np.zeros((n, 3))
        pins = {0: X[0] + [0.0, 0.0, 0.02], 1: X[1] + [0.01, 0.0, 0.0]}
        pinned = np.zeros(n, dtype=np.bool_)
        target = np.zeros((n, 3))
        for i, at in pins.items():
            pinned[i] = True
            target[i] = at
        flat_edges = edges.reshape(-1)
        for _ in range(300):
            js_step(q_js, v_js, L, flat_edges, p, h, {i: list(at) for i, at in pins.items()})
            sim.spring_forces(q_nb, edges, L, p["k"], p["compression"], p["hardening"], a_nb)
            sim.integrate(q_nb, v_nb, a_nb, h, p["drag"], p["mu"], p["gravity"], p["table"], 2, pinned, target)
        dq = np.abs(q_js.reshape(n, 3) - q_nb).max()
        dv = np.abs(v_js.reshape(n, 3) - v_nb).max()
        touching = (q_nb[:, 2] <= p["table"] + 1e-12).sum()
        assert dq < 1e-12 and dv < 1e-9, (name, dq, dv)
        assert touching > 0, f"{name}: test never touched the table"
        print(f"  {name}: max |dq| {dq:.1e} m, max |dv| {dv:.1e} m/s after 300 steps, {touching} anchors on the table")


def test_up_axis_permutation():
    """The same body with y up (bear convention) gives the same motion as with z up."""
    rng = np.random.default_rng(1)
    X, edges, L = random_body(rng)
    n = len(X)
    perm = [2, 0, 1]  # (x, y, z)_zup -> columns so that the z-up axis lands in column 1
    Xy = np.empty_like(X)
    Xy[:, 1], Xy[:, 2], Xy[:, 0] = X[:, 2], X[:, 0], X[:, 1]
    res = []
    for Q, up in ((X.copy(), 2), (Xy.copy(), 1)):
        v, a = np.zeros((n, 3)), np.zeros((n, 3))
        pinned, target = np.zeros(n, dtype=np.bool_), np.zeros((n, 3))
        for _ in range(300):
            sim.spring_forces(Q, edges, L, 5000.0, 0.7, 1.0, a)
            sim.integrate(Q, v, a, 1 / 512, 3.0, 0.5, 9.81, 0.0, up, pinned, target)
        res.append(Q)
    back = np.empty_like(res[1])
    back[:, 2], back[:, 0], back[:, 1] = res[1][:, 1], res[1][:, 2], res[1][:, 0]
    d = np.abs(back - res[0]).max()
    assert d < 1e-12, d
    print(f"  y-up vs z-up: max difference {d:.1e} m")
    del perm


def test_static_pre_strain_creep_is_idle_at_rest():
    """creep() leaves rest lengths alone while every edge is within the yield band."""
    rng = np.random.default_rng(2)
    X, edges, L = random_body(rng)
    l0 = np.linalg.norm(X[edges[:, 1]] - X[edges[:, 0]], axis=1)
    e0 = l0 / L - 1  # pre-strain: frame-0 length is the reference length
    L2 = L.copy()
    sim.creep(X, edges, L2, e0, 0.05, 10.0, 1 / 512)
    assert np.array_equal(L2, L)
    # stretch one edge by 20%: its rest length must grow toward l / (1 + yield) and nothing else changes
    Y = X.copy()
    i0 = edges[0]
    Y[i0[1]] = X[i0[0]] + 1.2 * (X[i0[1]] - X[i0[0]])
    L3 = L.copy()
    for _ in range(20000):
        sim.creep(Y, edges, L3, e0, 0.05, 50.0, 1 / 512)
    l = np.linalg.norm(Y[i0[1]] - Y[i0[0]])
    R = L3[0] * (1 + e0[0])
    assert abs(l / R - 1.05) < 1e-6, l / R
    moved = np.where(L3 != L)[0]
    print(f"  creep: stretched edge ends at plastic strain {l / R - 1:.4f} (yield 0.05); {len(moved)} edges changed")


def test_rollout_pins_follow_gripper_rotation():
    """A grasp pins the anchors near the fingertip to the gripper's rigid motion (translation and
    rotation), and releases them when the grasp id goes back to -1."""
    rng = np.random.default_rng(3)
    X, edges, L = random_body(rng, 60)
    X[:, 2] -= X[:, 2].min()  # sits on the table (z up here)
    L = np.linalg.norm(X[edges[:, 1]] - X[edges[:, 0]], axis=1)
    n, T = len(X), 31
    tips = np.zeros((T, 1, 3))
    rots = np.zeros((T, 1, 3, 3))
    ang = np.linspace(0, 0.6, T)  # rotate about the vertical axis while lifting
    for t in range(T):
        c, s = math.cos(ang[t]), math.sin(ang[t])
        rots[t, 0] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        tips[t, 0] = X[0] + [0, 0, 0.002 * t]
    relrot = np.zeros((T, 1, 3))
    for t in range(T - 1):
        relrot[t, 0] = [0, 0, ang[t + 1] - ang[t]]
    gid = np.full((T, 1), -1, dtype=np.int64)
    gid[5:25] = 0
    par = np.zeros(sim.NPAR)
    # no gravity, so the random (not necessarily rigid) network stays put until it is grasped
    par[[sim.P_K, sim.P_COMP, sim.P_DRAG, sim.P_MU, sim.P_GRAV, sim.P_TABLE, sim.P_YIELD]] = [2000, 1, 5, 0.5, 0.0, -1.0, -1]
    out = np.zeros((T, n, 3))
    ok = sim.rollout_anchors(X, edges.astype(np.int64), L, np.zeros(len(L)), par, 2, 18, tips, rots, relrot, gid, 0.04, 1,
                             np.zeros((T, 1), dtype=np.bool_), out)
    assert ok
    assert np.abs(out[5] - X).max() < 1e-12  # at rest before the grasp
    d = np.linalg.norm(out[5] - tips[5, 0], axis=1)
    held = d <= 0.04
    held[np.argmin(d)] = True  # attach_min = 1: the nearest anchor is always taken
    assert held.sum() >= 3, held.sum()
    for t in (10, 20, 24):
        R = rots[t, 0] @ rots[5, 0].T
        want = (out[5, held] - tips[5, 0]) @ R.T + tips[t, 0]
        assert np.abs(out[t, held] - want).max() < 1e-12, t
    R = rots[30, 0] @ rots[5, 0].T  # released at frame 25: no longer locked to the gripper
    off = np.abs(out[30, held] - ((out[5, held] - tips[5, 0]) @ R.T + tips[30, 0])).max()
    assert off > 1e-3, off
    print(f"  pins: {held.sum()} anchors follow the gripper's translation and rotation exactly while held; "
          f"{off * 1000:.1f} mm off the gripper 5 frames after release")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("all sim tests pass")
