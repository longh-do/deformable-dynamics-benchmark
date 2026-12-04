"""Mass-spring simulator: a direct port of the force law and integrator of the company's cloth/rope demo
(`../../live_demo.html`, `class Body`, methods `forces` and `step`), generalised to any up axis.

Demo laws (all per unit anchor mass, so forces are accelerations):
  edge force along the edge, strain e = l/L - 1:
      k * L * ((e < 0 ? compression : 1) * e + hardening * (g^2 + 0.5 * ex)),
      g = clamp(e, 0, 0.25), ex = max(0, e - 0.25)
  velocity  v <- exp(-drag * h) * v + (a - gravity * up) * h,  position x <- x + h * v   (symplectic Euler)
  table     if x_up < table: horizontal v scaled by max(0, 1 - mu * max(0, -v_up) / |v_horizontal|),
            v_up = 0, x = x_old + h * v, x_up = table
  pins      x <- target, v = (target - x_old) / h

Additions for the bear, all off by default so the plain demo law is recovered:
  - `creep`: rest lengths flow toward the current length once the strain (measured from the frame-0
    length, see body.py) passes a yield strain: dR/dt = rate * (l - R (1 + yield)) above +yield,
    rate * (l - R (1 - yield)) below -yield, where R = L (1 + e0) is the reference length.
  - `push`: kinematic sphere colliders (open fingertips) that push anchors out of a sphere.
  - the gripper drives pins with its full rigid motion (position and rotation), interpolated per substep.
"""
import math

import numpy as np
from numba import njit

# parameter vector layout used by the compiled kernels
P_K, P_COMP, P_HARD, P_DRAG, P_MU, P_GRAV, P_TABLE, P_YIELD, P_RATE, P_PUSH_R = range(10)
NPAR = 10


@njit(cache=True)
def spring_forces(q, edges, L, k, comp, hard, a):
    """Demo `forces()` for the stretch springs: fills a (n, 3) with accelerations."""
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
        f = k * ((comp if e < 0.0 else 1.0) * e + hard * (g * g + 0.5 * ex)) * L[i] / max(l, 1e-12)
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
def integrate(q, v, a, h, drag, mu, gravity, table, up, pinned, target):
    """Demo `step()` after `forces()`: pins, symplectic Euler, frictional table on axis `up`."""
    d = math.exp(-drag * h)
    t1 = (up + 1) % 3
    t2 = (up + 2) % 3
    for i in range(q.shape[0]):
        if pinned[i]:
            for c in range(3):
                v[i, c] = (target[i, c] - q[i, c]) / h
                q[i, c] = target[i, c]
            continue
        x = q[i, 0]
        y = q[i, 1]
        z = q[i, 2]
        old = (x, y, z)
        for c in range(3):
            acc = a[i, c] - (gravity if c == up else 0.0)
            v[i, c] = d * v[i, c] + acc * h
            q[i, c] = old[c] + h * v[i, c]
        if q[i, up] < table:
            vt = math.sqrt(v[i, t1] * v[i, t1] + v[i, t2] * v[i, t2])
            f = max(0.0, 1.0 - mu * max(0.0, -v[i, up]) / max(1e-12, vt))
            v[i, t1] *= f
            v[i, t2] *= f
            v[i, up] = 0.0
            q[i, t1] = old[t1] + h * v[i, t1]
            q[i, t2] = old[t2] + h * v[i, t2]
            q[i, up] = table


@njit(cache=True)
def creep(q, edges, L, e0, yld, rate, h):
    """Rest-length flow beyond a yield strain. R = L (1 + e0) is the reference length (the frame-0
    edge length at t = 0); the plastic strain is l / R - 1. L moves with R so the pre-strain e0 is kept."""
    if rate <= 0.0:
        return
    s = min(1.0, rate * h)
    for i in range(edges.shape[0]):
        u = edges[i, 0]
        w = edges[i, 1]
        x = q[w, 0] - q[u, 0]
        y = q[w, 1] - q[u, 1]
        z = q[w, 2] - q[u, 2]
        l = math.sqrt(x * x + y * y + z * z)
        R = L[i] * (1.0 + e0[i])
        if l > R * (1.0 + yld):
            R += s * (l - R * (1.0 + yld))
        elif l < R * (1.0 - yld):
            R += s * (l - R * (1.0 - yld))
        else:
            continue
        L[i] = R / (1.0 + e0[i])


@njit(cache=True)
def rodrigues(w, R):
    """Rotation matrix of the axis-angle vector w into R (3, 3)."""
    th = math.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
    if th < 1e-12:
        for i in range(3):
            for j in range(3):
                R[i, j] = 1.0 if i == j else 0.0
        return
    kx = w[0] / th
    ky = w[1] / th
    kz = w[2] / th
    c = math.cos(th)
    s = math.sin(th)
    C = 1.0 - c
    R[0, 0] = c + kx * kx * C
    R[0, 1] = kx * ky * C - kz * s
    R[0, 2] = kx * kz * C + ky * s
    R[1, 0] = ky * kx * C + kz * s
    R[1, 1] = c + ky * ky * C
    R[1, 2] = ky * kz * C - kx * s
    R[2, 0] = kz * kx * C - ky * s
    R[2, 1] = kz * ky * C + kx * s
    R[2, 2] = c + kz * kz * C


@njit(cache=True)
def rollout_anchors(q0, edges, L0, e0, par, up, substeps, tips, rots, relrot, grasp_id, attach_r,
                    attach_min, push_on, out):
    """Open-loop rollout of the anchors over T frames.

    q0 (n, 3) start positions (at rest); edges (E, 2); L0 (E,) rest lengths; e0 (E,) pre-strain;
    par (NPAR,) parameters; tips (T, A, 3), rots (T, A, 3, 3) gripper fingertip and rotation per frame;
    relrot (T, A, 3) axis-angle of rots[t]^T rots[t+1] (frame t -> t+1, last row unused);
    grasp_id (T, A) int: -1 = arm not holding, otherwise an id that changes when a new grasp starts;
    attach_r: anchors within this distance of the fingertip are pinned when a grasp starts (at least
    the attach_min nearest anchors); push_on (T, A) bool: the arm's fingertip sphere pushes anchors.
    Writes anchor positions per frame into out (T, n, 3); out[0] = q0. Returns False if it blew up.
    """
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
    local = np.zeros((A, n, 3))  # pinned anchors' coordinates in the gripper frame at grasp start
    held = np.zeros((A, n), dtype=np.bool_)
    exempt = np.zeros((A, n), dtype=np.bool_)  # just released: not pushed by that arm until clear of its sphere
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
        # grasp events at frame t (the gripper pose of frame t, anchors where the simulation has them)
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
                        for c in range(3):  # R^T (q - tip)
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
            spring_forces(q, edges, L, k, comp, hard, a)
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
                            # move the anchor to the sphere surface; remove its inward velocity
                            # relative to the fingertip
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
