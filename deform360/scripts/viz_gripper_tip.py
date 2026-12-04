"""Interactive 3D view: bear tracked points, logged gripper pose (wrist), its axes,
and the fingertip point ~19 cm along the gripper's local +y.

Usage: python scripts/viz_gripper_tip.py [object] [episode] [step]
Writes out/<object>_ep<k>_gripper_tip.html (open in a browser; drag to rotate, slider for time).
"""
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d360

TIP_LOCAL = d360.TIP  # fingertip point in the gripper's local frame (d360.py, from NOTES.md fit)
LAG = d360.SHIFT  # tracked frame t <-> gripper frame t + SHIFT (d360.py)
AXIS_LEN = 0.06

obj = sys.argv[1] if len(sys.argv) > 1 else "163-bear"
ep = int(sys.argv[2]) if len(sys.argv) > 2 else 0
step = int(sys.argv[3]) if len(sys.argv) > 3 else 6

ep_dir = d360.episode_dir(obj, ep)
pts = d360.load_points(ep_dir)
robot = d360.load_robot(ep_dir)
T = np.asarray(robot["T_worlds"])
if T.ndim == 3:
    T = T[:, None]  # (frames, arms, 4, 4)
n_arms = T.shape[1]

rng = np.random.default_rng(0)
sub = rng.choice(len(pts[0]["pts"]), size=min(3000, len(pts[0]["pts"])), replace=False)
ARM_COL = ["#d62728", "#1f77b4"]


def traces(t):
    P = pts[t]["pts"][sub]
    out = [go.Scatter3d(x=P[:, 0], y=P[:, 2], z=P[:, 1], mode="markers",
                        marker=dict(size=1.5, color="#e377c2"), name="bear (tracked points)")]
    for a in range(n_arms):
        M = T[min(t + LAG, len(T) - 1), a]
        R, p = M[:3, :3], M[:3, 3]
        tip = R @ TIP_LOCAL + p
        c = ARM_COL[a]
        # wrist -> tip along local y
        out.append(go.Scatter3d(x=[p[0], tip[0]], y=[p[2], tip[2]], z=[p[1], tip[1]], mode="lines",
                                line=dict(color=c, width=6, dash="dash"),
                                name=f"arm {a}: +19 cm along gripper y"))
        out.append(go.Scatter3d(x=[p[0]], y=[p[2]], z=[p[1]], mode="markers+text", text=["logged pose"],
                                marker=dict(size=6, color=c, symbol="square"), name=f"arm {a}: logged pose (wrist)"))
        out.append(go.Scatter3d(x=[tip[0]], y=[tip[2]], z=[tip[1]], mode="markers+text", text=["fingertip"],
                                marker=dict(size=7, color=c, symbol="diamond"), name=f"arm {a}: fingertip (contact)"))
        for k, (ac, lbl) in enumerate([("red", "x"), ("green", "y"), ("blue", "z")]):
            e = p + R[:, k] * AXIS_LEN
            out.append(go.Scatter3d(x=[p[0], e[0]], y=[p[2], e[2]], z=[p[1], e[1]], mode="lines",
                                    line=dict(color=ac, width=4), showlegend=(a == 0),
                                    name=f"gripper local {lbl}-axis"))
    return out


frames_idx = list(range(0, len(pts), step))
fig = go.Figure(data=traces(0),
                frames=[go.Frame(data=traces(t), name=str(t)) for t in frames_idx])

# fixed bounds over the whole episode (plot axes: x, z(world), y(world)=up)
allp = np.concatenate([pts[t]["pts"][sub] for t in frames_idx])
wr = T[:, :, :3, 3].reshape(-1, 3)
tips = np.einsum("faij,j->fai", T[:, :, :3, :3], TIP_LOCAL).reshape(-1, 3) + wr
B = np.concatenate([allp, wr, tips])
lo, hi = B.min(0) - 0.03, B.max(0) + 0.03
fig.update_layout(
    title=f"{obj} episode {ep}: logged gripper pose vs fingertip (tip = R·[0.007, 0.192, −0.003] + p)",
    scene=dict(xaxis=dict(title="x (m)", range=[lo[0], hi[0]]),
               yaxis=dict(title="z (m)", range=[lo[2], hi[2]]),
               zaxis=dict(title="y = up (m)", range=[lo[1], hi[1]]),
               aspectmode="data"),
    updatemenus=[dict(type="buttons", x=0.05, y=0.05, buttons=[
        dict(label="▶ play", method="animate",
             args=[None, dict(frame=dict(duration=80, redraw=True), fromcurrent=True)]),
        dict(label="❚❚ pause", method="animate",
             args=[[None], dict(frame=dict(duration=0), mode="immediate")])])],
    sliders=[dict(steps=[dict(method="animate", label=f"{t/30:.1f}s",
                              args=[[str(t)], dict(frame=dict(duration=0, redraw=True), mode="immediate")])
                         for t in frames_idx], currentvalue=dict(prefix="time: "))],
)
out = Path(__file__).resolve().parent.parent / "out" / f"{obj}_ep{ep}_gripper_tip.html"
fig.write_html(out, include_plotlyjs="cdn")
print(out)
