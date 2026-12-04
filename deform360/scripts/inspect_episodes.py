"""Per-session summary of gripper vs. object motion for one Deform360 object.

For each session: when the fingertips reach the object, when it starts moving,
when the gripper lets go, and how much of the motion is non-rigid (what is left
after the best possible rigid fit, i.e. the floor for any rigid-body model such
as a per-object translation + rotation state).

Usage: .venv/bin/python -I scripts/inspect_episodes.py 163-bear
Writes out/<object>_sessions.md and out/<object>_ep<k>.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d360

FPS = 30
SHIFT, TIP = d360.SHIFT, d360.TIP  # point-frame/gripper-log offset and fingertip point (defined in d360.py)
CONTACT_M = 0.015  # fingertips within 1.5 cm of the surface counts as touching
MOVE_M = 0.003  # object "moving" once its 95th-percentile point has moved 3 mm


def kabsch_residual(X, Y):
    """Per-point distance left after the best rigid transform mapping X onto Y."""
    cx, cy = X.mean(0), Y.mean(0)
    U, _, Vt = np.linalg.svd((X - cx).T @ (Y - cy))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return np.linalg.norm((X - cx) @ R.T + cy - Y, axis=1)


def first(mask, start=0):
    idx = np.where(mask[start:])[0]
    return int(idx[0]) + start if len(idx) else None


def analyse(obj, e):
    ep = d360.episode_dir(obj, e)
    r = d360.load_robot(ep)
    T, O = r["T_worlds"], r["openings"]
    if not r["bimanual"]:
        T, O = T[:, None], O[:, None]
    pts = d360.load_points(ep)
    P = np.stack([p["pts"] for p in pts])
    n = len(P)
    Tt, Ot = T[SHIFT : SHIFT + n], O[SHIFT : SHIFT + n]

    tips = np.einsum("tgij,j->tgi", Tt[..., :3, :3], TIP) + Tt[..., :3, 3]  # (n, grippers, 3)
    dist = np.stack([cKDTree(P[t]).query(tips[t])[0] for t in range(n)])  # (n, grippers)
    disp = np.linalg.norm(P - P[0], axis=2)
    p95 = np.percentile(disp, 95, axis=1)
    centroid = np.linalg.norm(P.mean(1) - P[0].mean(0), axis=1)
    sub = np.random.default_rng(0).choice(P.shape[1], 2000, replace=False)
    res = np.stack([kabsch_residual(P[0, sub], P[t, sub]) for t in range(n)])
    nonrigid, nonrigid95 = res.mean(1), np.percentile(res, 95, axis=1)

    near = first(dist.min(1) < CONTACT_M)
    move = first(p95 > MOVE_M)
    peak = int(np.argmax(p95))
    # release: after the peak, the first frame where every touching gripper is back beyond contact range
    release = first(dist.min(1) > 2 * CONTACT_M, peak)

    row = dict(
        session=e,
        arms=2 if r["bimanual"] else 1,
        frames=n,
        near=near,
        moves=move,
        release=release,
        moved_p95_cm=p95[peak] * 100,
        centroid_cm=centroid.max() * 100,
        noise_mm=nonrigid[: max(near or 0, 1)].max() * 1000,
        nonrigid_peak_cm=nonrigid.max() * 100,
        nonrigid_peak_p95_cm=nonrigid95.max() * 100,
        nonrigid_end_cm=nonrigid[-20:].mean() * 100,
        nonrigid_end_p95_cm=nonrigid95[-20:].mean() * 100,
    )
    return row, dict(dist=dist, open=Ot, p95=p95, centroid=centroid, nonrigid=nonrigid, nonrigid95=nonrigid95, tips=tips, P0=P[0])


def plot(obj, e, row, s, out):
    t = np.arange(len(s["p95"])) / FPS
    fig = plt.figure(figsize=(13, 7.5))
    ax1 = fig.add_subplot(2, 2, 1)
    for g in range(s["dist"].shape[1]):
        ax1.plot(t, s["dist"][:, g] * 100, label=f"fingertips {g} to bear (cm)")
        ax1.plot(t, s["open"][:, g] * 100, "--", label=f"gripper {g} opening (x100)")
    ax1.axhline(CONTACT_M * 100, color="grey", lw=0.8)
    ax1.set_ylabel("cm")
    ax1.set_title("Gripper")
    ax1.legend(fontsize=7)
    ax2 = fig.add_subplot(2, 2, 3, sharex=ax1)
    ax2.plot(t, s["p95"] * 100, label="95th-pct point displacement")
    ax2.plot(t, s["centroid"] * 100, label="centroid displacement (rigid part)")
    ax2.plot(t, s["nonrigid"] * 100, label="non-rigid residual, mean (best rigid fit)")
    ax2.plot(t, s["nonrigid95"] * 100, label="non-rigid residual, 95th pct")
    ax2.set_xlabel("seconds")
    ax2.set_ylabel("cm")
    ax2.set_title("Bear motion")
    ax2.legend(fontsize=7)
    for ax in (ax1, ax2):
        for key, c in (("near", "green"), ("moves", "orange"), ("release", "red")):
            if row[key] is not None:
                ax.axvline(row[key] / FPS, color=c, lw=0.8, ls=":")
    ax3 = fig.add_subplot(1, 2, 2, projection="3d")
    P0 = s["P0"][::4]
    ax3.scatter(P0[:, 0], P0[:, 1], P0[:, 2], s=0.5, c="tan", alpha=0.5)
    for g in range(s["tips"].shape[1]):
        tp = s["tips"][:, g]
        ax3.scatter(tp[:, 0], tp[:, 1], tp[:, 2], c=np.arange(len(tp)), cmap="viridis", s=3)
    ax3.set_title("Bear at frame 0 + fingertip path (dark = early)")
    ax3.set_box_aspect(np.ptp(np.vstack([s["P0"], s["tips"].reshape(-1, 3)]), axis=0))
    fig.suptitle(
        f"{obj} session {e} ({row['arms']}-arm): fingertips near {row['near']}, bear moves {row['moves']}, "
        f"release {row['release']} (frames @30fps); peak non-rigid {row['nonrigid_peak_cm']:.1f} cm"
    )
    fig.tight_layout()
    fig.savefig(out / f"{obj}_ep{e}.png", dpi=110)
    plt.close(fig)


def main():
    obj = sys.argv[1]
    out = Path(__file__).resolve().parent.parent / "out"
    out.mkdir(exist_ok=True)
    rows = []
    for e in range(10):
        if not (d360.episode_dir(obj, e) / "pcd_clean").exists():
            continue
        row, s = analyse(obj, e)
        plot(obj, e, row, s, out)
        rows.append(row)
        print(row)
    keys = list(rows[0])
    fmt = lambda v: "—" if v is None else (f"{v:.1f}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(fmt(r[k]) for k in keys) + " |" for r in rows]
    (out / f"{obj}_sessions.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
