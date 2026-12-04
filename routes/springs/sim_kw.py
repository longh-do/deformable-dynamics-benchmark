"""Per-spring stiffness version of sim.rollout_anchors (experimental variant `thick`).

Identical to sim.py's kernel except that spring i has stiffness k * kmul[i] (kmul = ones gives the
same numbers as sim.rollout_anchors bit for bit). Kept in its own file so that fits already running
on sim.py are never affected.
"""
import math

import numpy as np
from numba import njit

from sim import NPAR, P_COMP, P_DRAG, P_GRAV, P_HARD, P_K, P_MU, P_PUSH_R, P_RATE, P_TABLE, P_YIELD, creep, integrate, rodrigues  # noqa: F401


@njit(cache=True)
def spring_forces_kw(q, edges, L, k, kmul, comp, hard, a):
    a[:] = 0.0
    for i in range(edges.shape[0]):
        u = edges[i, 0]
        w = edges[i, 1]
        x = q[w, 0] - q[u, 0]
        y = q[w, 1] - q[u, 1]
        z = q[w, 2] - q[u, 2]
        l = math.sqrt(x * x + y * y + z * z)
        e = l / L[i] - 1.0
        g = min(0.25, max(0.0, e))
        ex = max(0.0, e - 0.25)
        f = (k * kmul[i]) * ((comp if e < 0.0 else 1.0) * e + hard * (g * g + 0.5 * ex)) * L[i] / max(l, 1e-12)
        x *= f
        y *= f
        z *= f
        a[u, 0] += x
        a[u, 1] += y
        a[u, 2] += z
        a[w, 0] -= x
        a[w, 1] -= y
        a[w, 2] -= z


@njit(cache=True)
def rollout_anchors_kw(q0, edges, L0, e0, kmul, par, up, substeps, tips, rots, relrot, grasp_id, attach_r,
                       attach_min, push_on, out):
    """sim.rollout_anchors with per-spring stiffness multipliers kmul (E,)."""
    n = q0.shape[0]
    T = tips.shape[0]
    A = tips.shape[1]
    h = 1.0 / (30.0 * substeps)
    q = q0.copy()
    v = np.zeros_like(q)
    a = np.zeros_like(q)
    L = L0.copy()
    pinned = np.zeros(n, dtype=np.bool_)
    target = np.zeros_like(q)
    local = np.zeros((A, n, 3))
    held = np.zeros((A, n), dtype=np.bool_)
    exempt = np.zeros((A, n), dtype=np.bool_)
    cur = np.full(A, -1, dtype=np.int64)
    Rs = np.zeros((3, 3))
    Rt = np.zeros((3, 3))
    tip = np.zeros(3)
    dist = np.zeros(n)
    k, comp, hard = par[P_K], par[P_COMP], par[P_HARD]
    drag, mu, grav, table = par[P_DRAG], par[P_MU], par[P_GRAV], par[P_TABLE]
    yld, rate, push_r = par[P_YIELD], par[P_RATE], par[P_PUSH_R]
    out[0] = q
    for t in range(T - 1):
        for arm in range(A):
            g = grasp_id[t, arm]
            if g != cur[arm]:
                for i in range(n):
                    if held[arm, i]:
                        exempt[arm, i] = True
                    held[arm, i] = False
                if g >= 0:
                    R = rots[t, arm]
                    for i in range(n):
                        dx = q[i, 0] - tips[t, arm, 0]
                        dy = q[i, 1] - tips[t, arm, 1]
                        dz = q[i, 2] - tips[t, arm, 2]
                        dist[i] = math.sqrt(dx * dx + dy * dy + dz * dz)
                    order = np.argsort(dist)
                    for r in range(n):
                        i = order[r]
                        if dist[i] > attach_r and r >= attach_min:
                            break
                        held[arm, i] = True
                        for c in range(3):
                            local[arm, i, c] = (R[0, c] * (q[i, 0] - tips[t, arm, 0]) + R[1, c] * (q[i, 1] - tips[t, arm, 1])
                                                + R[2, c] * (q[i, 2] - tips[t, arm, 2]))
                cur[arm] = g
        for i in range(n):
            pinned[i] = False
        for arm in range(A):
            for i in range(n):
                if held[arm, i]:
                    pinned[i] = True
        for s in range(1, substeps + 1):
            f = s / substeps
            for arm in range(A):
                for c in range(3):
                    tip[c] = (1.0 - f) * tips[t, arm, c] + f * tips[t + 1, arm, c]
                if cur[arm] >= 0:
                    rodrigues(relrot[t, arm] * f, Rs)
                    for i in range(3):
                        for j in range(3):
                            Rt[i, j] = rots[t, arm, i, 0] * Rs[0, j] + rots[t, arm, i, 1] * Rs[1, j] + rots[t, arm, i, 2] * Rs[2, j]
                    for i in range(n):
                        if held[arm, i]:
                            for c in range(3):
                                target[i, c] = tip[c] + Rt[c, 0] * local[arm, i, 0] + Rt[c, 1] * local[arm, i, 1] + Rt[c, 2] * local[arm, i, 2]
            spring_forces_kw(q, edges, L, k, kmul, comp, hard, a)
            integrate(q, v, a, h, drag, mu, grav, table, up, pinned, target)
            if push_r > 0.0:
                for arm in range(A):
                    if not push_on[t, arm] or cur[arm] >= 0:
                        continue
                    for c in range(3):
                        tip[c] = (1.0 - f) * tips[t, arm, c] + f * tips[t + 1, arm, c]
                    for i in range(n):
                        if pinned[i]:
                            continue
                        dx = q[i, 0] - tip[0]
                        dy = q[i, 1] - tip[1]
                        dz = q[i, 2] - tip[2]
                        d = math.sqrt(dx * dx + dy * dy + dz * dz)
                        if exempt[arm, i]:
                            if d >= push_r:
                                exempt[arm, i] = False
                            continue
                        if d < push_r:
                            if d < 1e-9:
                                dx, dy, dz, d = 0.0, 1.0, 0.0, 1.0
                            nx, ny, nz = dx / d, dy / d, dz / d
                            q[i, 0] = tip[0] + push_r * nx
                            q[i, 1] = tip[1] + push_r * ny
                            q[i, 2] = tip[2] + push_r * nz
                            vtx = (tips[t + 1, arm, 0] - tips[t, arm, 0]) * 30.0
                            vty = (tips[t + 1, arm, 1] - tips[t, arm, 1]) * 30.0
                            vtz = (tips[t + 1, arm, 2] - tips[t, arm, 2]) * 30.0
                            rel = (v[i, 0] - vtx) * nx + (v[i, 1] - vty) * ny + (v[i, 2] - vtz) * nz
                            if rel < 0.0:
                                v[i, 0] -= rel * nx
                                v[i, 1] -= rel * ny
                                v[i, 2] -= rel * nz
                            if q[i, up] < table:
                                q[i, up] = table
            if yld >= 0.0 and rate > 0.0:
                creep(q, edges, L, e0, yld, rate, h)
        out[t + 1] = q
        for i in range(n):
            for c in range(3):
                if not math.isfinite(q[i, c]) or abs(q[i, c]) > 3.0:
                    out[t + 1:] = np.nan
                    return False
    return True
