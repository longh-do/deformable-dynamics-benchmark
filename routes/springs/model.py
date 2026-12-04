"""Fitted spring model on anchor points: the benchmark interface (fit / rollout).

A model is a structural config (anchor count, spring radius, which mechanisms are on) plus a few
global numbers fitted by CMA-ES on the training sessions. Per session, everything is built from
what a model may see (README "What a model may see"): the frame-0 points, the gripper trajectory,
the table plane and gravity.
"""
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "deform360" / "scripts"))
import body as B  # noqa: E402
import d360  # noqa: E402
import metrics  # noqa: E402
import sim  # noqa: E402
from models.grasp import grasps  # noqa: E402

FPS = 30
DEMO_H = 1.0 / 512  # the demo's step cap

# Fitted numbers: name -> (low, high, scale). "log": value = 10 ** u. Search runs on [0, 1] per name.
SPACE = {
    "k": (3.5, 5.5, "log"),  # spring stiffness (acceleration per metre of extension)
    "compression": (-0.6, 0.6, "log"),  # stiffness factor for compressed springs
    "hardening": (0.0, 10.0, "lin"),
    "drag": (-1.0, 2.0, "log"),  # velocity damping rate, 1/s
    "mu": (0.0, 2.0, "lin"),  # table friction
    "attach_r": (0.01, 0.06, "lin"),  # metres: anchors pinned to a closing gripper
    "yield": (0.0, 0.3, "lin"),  # creep: plastic strain threshold
    "rate": (-2.0, 2.0, "log"),  # creep: flow rate, 1/s
    "push_r": (0.005, 0.05, "lin"),  # metres: open-fingertip sphere collider
    "release": (0.05, 0.6, "lin"),  # grasp ends once the opening rises this fraction of (open - closed) above its hold level
    "gscale": (-1.5, 0.0, "log"),  # gravity (weight per stiffness) scale; only fitted when listed in fit_names
    "beta_k": (-1.0, 3.0, "lin"),  # thickness exponent: spring k scales as (local thickness / median)^beta_k
}


# CMA-ES start point (centre of the search): demo-like numbers, k above the buckling thresholds
START = dict(k=3e4, compression=1.0, hardening=0.5, drag=2.0, mu=0.5, attach_r=0.03, release=0.25,
             push_r=0.015, rate=0.3)
START["yield"] = 0.05
START["gscale"] = 0.3
START["beta_k"] = 0.5


@dataclass
class Config:
    """Structural choices (not fitted)."""
    K: int = 200  # anchors
    radius_factor: float = 2.2  # springs between anchors closer than this many mean spacings
    min_degree: int = 6
    skin_m: int = 6  # anchors per tracked point
    skin_reg: float = 0.05
    attach_min: int = 3  # a grasp pins at least this many nearest anchors
    creep: bool = True  # rest-length creep beyond a yield strain
    push: bool = True  # open fingertips push anchors (sphere collider)
    fit_names: tuple = ("k", "compression", "hardening", "drag", "mu", "attach_r", "yield", "rate", "push_r", "release")
    fixed: dict = field(default_factory=dict)  # parameters held at a given value
    space: dict = field(default_factory=dict)  # search-box overrides: name -> (low, high, "lin"|"log")
    release_rule: str = "mine"  # "mine" (schedule) or "w1" (worker 1's shared detector, schedule_w1)
    thick: bool = False  # per-spring stiffness k * (thickness / median)^beta_k (sim_kw kernel)
    layout_seed: int = None  # None: the default anchor layout; int: farthest-point sampling from a random voxel

    def names(self):
        out = [n for n in self.fit_names if n not in self.fixed]
        if not self.creep:
            out = [n for n in out if n not in ("yield", "rate")]
        if not self.push:
            out = [n for n in out if n != "push_r"]
        return out


def decode(u, names, space=None):
    """[0, 1] vector -> parameter dict (clipped to the box). `space` overrides SPACE entries."""
    space = {**SPACE, **(space or {})}
    out = {}
    for x, n in zip(np.clip(u, 0, 1), names):
        lo, hi, sc = space[n]
        v = lo + x * (hi - lo)
        out[n] = 10 ** v if sc == "log" else v
    return out


def encode(p, names, space=None):
    space = {**SPACE, **(space or {})}
    u = []
    for n in names:
        lo, hi, sc = space[n]
        v = math.log10(p[n]) if sc == "log" else p[n]
        u.append((v - lo) / (hi - lo))
    return np.array(u)


def full_params(p, cfg):
    q = dict(k=2e4, compression=1.0, hardening=0.0, drag=2.0, mu=0.5, attach_r=0.03, rate=0.0, push_r=0.0, release=0.5)
    q["yield"] = 0.05
    q.update(cfg.fixed)
    q.update(p)
    if not cfg.creep:
        q["rate"] = 0.0
    if not cfg.push:
        q["push_r"] = 0.0
    return q


@dataclass
class Prepared:
    """Everything one rollout needs that does not depend on the fitted numbers."""
    body: B.Body
    S: np.ndarray  # (N, n) skinning
    c: np.ndarray  # (N, 3)
    lam: float  # largest stiffness eigenvalue for unit k (stability of the explicit step)
    tips: np.ndarray
    rots: np.ndarray
    relrot: np.ndarray
    grasps: list  # (arm, start, end) from grasp.py's rule (end = opening back past the two-level midpoint)
    openings: np.ndarray  # (T, A)
    T: int
    thick: np.ndarray = None  # (E,) local body thickness per spring, for Config.thick


def gripper_arrays(grip, P0):
    """Fingertips, rotations, per-frame relative rotations and grasp.py's grasps (closed = opening
    nearer the closed level; a grasp starts at the first closed frame with the fingertip within
    1.5 cm of the frame-0 surface and ends when the opening is back past the midpoint)."""
    T, A = grip.tips.shape[:2]
    rel = np.zeros((T, A, 3))
    for a in range(A):
        R = Rotation.from_matrix(grip.rots[:, a])
        rel[:-1, a] = (R[:-1].inv() * R[1:]).as_rotvec()
    return np.ascontiguousarray(grip.tips), np.ascontiguousarray(grip.rots), rel, grasps(grip, P0)


def schedule_w1(prep, release):
    """Grasp ids (T, A) and push flags with worker 1's shared release detector (deform360
    models/grasp.py, task 1b.2): a grasp also ends when the arm's opening rises more than `release` x
    (open - closed level) above its lowest value since the grasp started (the frame before is the last
    one held). Same grasps and formula as grasp.grasps(grip, P0, release=release)."""
    T, A = prep.openings.shape
    gid = np.full((T, A), -1, dtype=np.int64)
    for i, (a, s, e) in enumerate(prep.grasps):
        lo, hi = metrics.opening_levels(prep.openings[:, a])
        x = prep.openings[s:e + 1, a]
        r = d360.first(x - np.minimum.accumulate(x) > release * (hi - lo))
        end = e if r is None else s + r - 1
        gid[s:end + 1, a] = i
    return gid, gid < 0


def schedule(prep, release, persist=3):
    """Grasp ids (T, A) and push flags. Release rule (model-visible: the whole opening trace is an
    input): a grasp ends just before the first frame in its second half where the opening stays
    above (median opening of the grasp) + release x (open - closed level) for `persist` frames, or
    at grasp.py's end if that never happens. grasp.py's midpoint rule lags the real release by up to
    1 s, and in sessions 5 and 7 the opening dips back to "closed" in mid-air after the real
    release (deform360 NOTES.md; PLAN.md decisions)."""
    T, A = prep.openings.shape
    gid = np.full((T, A), -1, dtype=np.int64)
    for i, (a, s, e) in enumerate(prep.grasps):
        o = prep.openings[:, a]
        lo, hi = metrics.opening_levels(o)
        above = o > np.median(o[s:e + 1]) + release * (hi - lo)
        end = e
        for t in range((s + e) // 2, T - persist + 1):
            if t > e + 1:
                break
            if above[t:t + persist].all():
                end = min(e, t - 1)
                break
        gid[s:end + 1, a] = i
    return gid, gid < 0


def max_eig_unit(b, w=None):
    """Largest eigenvalue of the spring stiffness matrix for k = 1 (power iteration); w (E,) optional
    per-spring stiffness multipliers."""
    E = b.edges
    d = b.X[E[:, 1]] - b.X[E[:, 0]]
    u = d / np.linalg.norm(d, axis=1, keepdims=True)
    x = np.random.default_rng(0).normal(size=b.X.shape)
    lam = 0.0
    for _ in range(200):
        r = ((x[E[:, 1]] - x[E[:, 0]]) * u).sum(1, keepdims=True) * u
        if w is not None:
            r = r * w[:, None]
        y = np.zeros_like(x)
        np.add.at(y, E[:, 0], -r)
        np.add.at(y, E[:, 1], r)
        lam = float(np.linalg.norm(y) / np.linalg.norm(x))
        x = y / np.linalg.norm(y)
    return lam


def prepare(start, grip, cfg):
    b = B.build(start.points, start.table_y, K=cfg.K, radius_factor=cfg.radius_factor, min_degree=cfg.min_degree,
                layout_seed=getattr(cfg, "layout_seed", None))
    S, c = B.skin(start.points, b.X, b.edges, b.solid, m=cfg.skin_m, reg=cfg.skin_reg)
    tips, rots, rel, gr = gripper_arrays(grip, start.points)
    return Prepared(b, S, c, max_eig_unit(b), tips, rots, rel, gr, np.asarray(grip.openings, dtype=np.float64), len(grip.tips),
                    B.edge_thickness(b) if getattr(cfg, "thick", False) else None)


def substeps_for(prep, p, h_cap=DEMO_H):
    """Substeps per 1/30 s frame: the demo's cap h <= 1/512 s, and h * omega_max <= 1.6 for the
    explicit step (omega_max^2 = largest stiffness eigenvalue, raised by compression/hardening)."""
    stiff = p["k"] * max(1.0, p["compression"], 1.0 + 0.5 * p["hardening"])
    h = min(h_cap, 1.6 / math.sqrt(prep.lam * stiff))
    return max(1, math.ceil((1.0 / FPS) / h - 1e-9))


def simulate(prep, p, cfg, h_cap=DEMO_H, rows=None):
    """Anchor trajectory (T, n, 3) and tracked points (T, N, 3) (or only the given point rows)."""
    b = prep.body
    gs = p.get("gscale", 1.0)
    thick = getattr(cfg, "thick", False)
    if thick:
        kmul = np.clip((prep.thick / np.median(prep.thick)) ** p["beta_k"], 0.05, 20.0)
        e0 = B.strain_for_tension(gs * b.tension / (p["k"] * kmul * b.l0), p["compression"], p["hardening"])
        L = b.l0 / (1.0 + e0)
    else:
        L, e0 = b.rest_lengths(p["k"], p["compression"], p["hardening"], gs)
    par = np.zeros(sim.NPAR)
    par[sim.P_K] = p["k"]
    par[sim.P_COMP] = p["compression"]
    par[sim.P_HARD] = p["hardening"]
    par[sim.P_DRAG] = p["drag"]
    par[sim.P_MU] = p["mu"]
    par[sim.P_GRAV] = b.gravity * gs
    par[sim.P_TABLE] = b.table_y
    par[sim.P_YIELD] = p["yield"] if p["rate"] > 0 else -1.0
    par[sim.P_RATE] = p["rate"]
    par[sim.P_PUSH_R] = p["push_r"]
    ns = substeps_for(replace(prep, lam=max_eig_unit(b, kmul)) if thick else prep, p, h_cap)
    q = np.zeros((prep.T, len(b.X), 3))
    rule = getattr(cfg, "release_rule", "mine")
    gid, push_on = (schedule_w1 if rule == "w1" else schedule)(prep, p["release"])
    if thick:
        import sim_kw
        ok = sim_kw.rollout_anchors_kw(b.X, b.edges, L, e0, kmul, par, B.UP, ns, prep.tips, prep.rots, prep.relrot, gid,
                                       p["attach_r"], cfg.attach_min, push_on, q)
    else:
        ok = sim.rollout_anchors(b.X, b.edges, L, e0, par, B.UP, ns, prep.tips, prep.rots, prep.relrot, gid,
                                 p["attach_r"], cfg.attach_min, push_on, q)
    S, c = (prep.S, prep.c) if rows is None else (prep.S[rows], prep.c[rows])
    return q, skin_points(S, c, q), ok, ns


def skin_points(S, c, q):
    """points (T, N, 3) = S @ anchors + c, as one matrix product."""
    T, n, _ = q.shape
    return (S @ q.transpose(1, 0, 2).reshape(n, -1)).reshape(len(S), T, 3).transpose(1, 0, 2) + c[None]


# ---------------------------------------------------------------- fitting

@dataclass
class FitSession:
    prep: Prepared
    rows: np.ndarray  # subsample of tracked points used in the loss
    top: np.ndarray  # bool over rows: in the session's most-moved 5% (training truth only)
    truth: np.ndarray  # (T, len(rows), 3)
    w0: int


def fit_session(s, cfg, n_points=1500, seed=0):
    start, grip = d360.model_inputs(s)
    prep = prepare(start, grip, cfg)
    P = s.points
    w0 = metrics.window(s.events, len(P))[0]
    peak = np.linalg.norm(P[w0:] - P[0], axis=-1).max(0)
    top_all = peak >= np.quantile(peak, 0.95)
    rng = np.random.default_rng(seed)
    rows = np.sort(np.r_[rng.choice(np.where(~top_all)[0], n_points, replace=False),
                         rng.choice(np.where(top_all)[0], min(top_all.sum(), n_points // 4), replace=False)])
    return FitSession(prep, rows, top_all[rows], P[:, rows], w0)


def loss_one(fs, p, cfg):
    """Window-mean point error on the subsample (other points) plus the most-moved 5% error, metres."""
    _, pts, ok, _ = simulate(fs.prep, p, cfg, rows=fs.rows)
    if not ok or not np.isfinite(pts).all():
        return 1.0
    err = np.linalg.norm(pts[fs.w0:] - fs.truth[fs.w0:], axis=-1)
    m_all = 0.95 * err[:, ~fs.top].mean() + 0.05 * err[:, fs.top].mean()  # all-point M1 (reweighted)
    return float(m_all + err[:, fs.top].mean())


_WORK = {}


def _init_worker(sessions, cfg, n_points):
    _WORK["fs"] = [fit_session(s, cfg, n_points) for s in sessions]
    _WORK["cfg"] = cfg


def _eval(u):
    cfg = _WORK["cfg"]
    p = full_params(decode(u, cfg.names(), getattr(cfg, "space", None)), cfg)
    return [loss_one(fs, p, cfg) for fs in _WORK["fs"]]


class SpringModel:
    name, label, oracle = "springs", "S1 fitted springs", False

    def __init__(self, cfg=None, **params):
        self.cfg = cfg or Config()
        self.params = full_params(params, self.cfg)
        self.fit_info = {}

    def rollout(self, start, grip):
        prep = prepare(start, grip, self.cfg)
        _, pts, ok, ns = simulate(prep, self.params, self.cfg)
        self.last = dict(ok=ok, substeps=ns, prep=prep)
        return pts

    def fit(self, train, popsize=16, maxiter=60, sigma0=0.25, n_points=1500, workers=None, seed=1, x0=None, log=None):
        import cma
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing as mp

        names = self.cfg.names()
        x0 = encode(START, names, getattr(self.cfg, "space", None)) if x0 is None else x0
        x0 = np.clip(x0, 0.02, 0.98)
        es = cma.CMAEvolutionStrategy(x0, sigma0, dict(bounds=[0, 1], popsize=popsize, maxiter=maxiter, seed=seed,
                                                       verbose=-9))
        workers = workers or max(1, min(popsize, (os.cpu_count() or 2) - 1))
        t0 = time.perf_counter()
        hist = []
        best = (np.inf, None, None)
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init_worker,
                                 initargs=(train, self.cfg, n_points)) as ex:
            while not es.stop():
                U = es.ask()
                per = list(ex.map(_eval, U))
                f = [float(np.mean(v)) for v in per]
                es.tell(U, f)
                i = int(np.argmin(f))
                if f[i] < best[0]:
                    best = (f[i], np.array(U[i]), per[i])
                hist.append(dict(it=es.countiter, best=best[0], gen_best=f[i], sigma=float(es.sigma),
                                 t=time.perf_counter() - t0))
                if log:
                    log(f"  gen {es.countiter:3d}: best {best[0] * 100:.3f} cm (gen {f[i] * 100:.3f}), sigma {es.sigma:.3f}, "
                        f"{time.perf_counter() - t0:.0f} s, {decode(best[1], names, getattr(self.cfg, "space", None))}")
        p = decode(best[1], names, getattr(self.cfg, "space", None))
        self.params = full_params(p, self.cfg)
        self.fit_info = dict(loss_cm=best[0] * 100, per_session_loss_cm=[x * 100 for x in best[2]], names=names,
                             u=best[1].tolist(), evals=es.countevals, iters=es.countiter, fit_seconds=time.perf_counter() - t0,
                             history=hist, config=asdict(self.cfg))
        return self.params

    def to_json(self):
        return json.dumps(dict(params=self.params, config=asdict(self.cfg), fit_info=self.fit_info), indent=1)
