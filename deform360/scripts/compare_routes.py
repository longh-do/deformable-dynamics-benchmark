"""One table over the baselines and every route (../routes/SCORING.md): writes out/routes.md.

Usage (from deform360/): .venv/bin/python -I scripts/compare_routes.py
Reads results/<model>/<mode>_test<k>.json (evaluate.py; the C2 and C3 controls of real models are stored
inside, under "swap" and "idle") and ../routes/*/pred/<variant>/<mode>_test<k>.score.json (score_pred.py; controls
are the variants `<variant>.swap` and `<variant>.idle`). Rows that read the truth (the reference ladder's
oracle rows, a file whose meta has "oracle": true, or a `<variant>.floor` representation floor) are shown
as ceilings and controls, without a claim level.

The claim level (SCORING.md section 7) is computed from the scores, the section 5 statistics and the C2
control. It cannot see section 6 (no leak, headline named in advance, ...) or the C4 / C5 controls, so it is
marked provisional.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d360
import skill
from evaluate import ORDER, RESULTS, ROOT

ROUTES = ROOT.parent / "routes"
ALL = [e for v in d360.MODES.values() for e in v]
MODE_OF = {e: m for m, v in d360.MODES.items() for e in v}
CONTROLS = (".swap", ".idle")
NAME = re.compile(r"(onearm|twoarm)_test\d+\.score\.json")
# identity columns, and what replaces them for a route without point identity (SCORING.md section 7)
POS, MOT, GRASP = "pos_skill", "motion_skill", "grasp_skill"
CLOUD_FOR = {POS: "chamfer_skill", MOT: "cloud_motion_skill", GRASP: "grasp_cover_skill"}
HEAD_COLS = [("position", POS), ("motion", MOT), ("peak frame", "peak_skill"), ("end state", "end_skill"),
             ("grasped region", GRASP), ("held", "held_skill"), ("after release", "after_release_skill"),
             ("hit ≤50%", "hit50"), ("Chamfer skill", "chamfer_skill"), ("cloud motion", "cloud_motion_skill"),
             ("grasp cover", "grasp_cover_skill")]
CM_COLS = [("M1", "m1_cm"), ("M7 top 5%", "m7_top_cm"), ("M1 other 95%", "m7_rest_cm"), ("M4 end", "m4_end_cm"),
           ("M2 Chamfer", "m2_chamfer_cm"), ("M8 top-5% cover", "m8_cover_cm")]


def load():
    """{(route, variant): {session: result}}, labels, and which rows read the truth."""
    rows, label, oracle = {}, {}, set()
    for p in sorted(RESULTS.glob("*/*.json")):
        r = json.loads(p.read_text())
        key = ("baseline", r["model"])
        rows.setdefault(key, {})[r["test_session"]] = r
        label[key] = r["label"]
        if r["oracle"]:
            oracle.add(key)
        for c in ("swap", "idle"):  # controls of the baselines, stored inside their result files
            if c in r:
                rows.setdefault(("baseline", f"{r['model']}.{c}"), {})[r["test_session"]] = dict(r[c], identity=True)
    for p in sorted(ROUTES.glob("*/pred/*/*.json")):
        if not NAME.fullmatch(p.name):  # only score_pred.py's files; routes keep other JSON there too
            continue
        r = json.loads(p.read_text())
        key = (r["route"], r["variant"])
        rows.setdefault(key, {})[r["test_session"]] = r
        label[key] = f"{r['route']} / {r['variant']}"
        if r.get("oracle") or r["variant"].endswith(".floor"):
            oracle.add(key)
    return rows, label, oracle


def col(g, key, eps):
    """Values of `key` over sessions `eps` of row g, or None if any session or value is missing."""
    v = [g[e].get(key) if e in g else None for e in eps]
    return None if None in v else np.array(v, dtype=float)


def identity_of(g):
    return all(r.get("identity", True) for r in g.values())


def pct(x, sign=True):
    return "—" if x is None else (f"{100 * x:+.0f}%" if sign else f"{100 * x:.0f}%")


def beats(a, b):
    """SCORING.md section 5 on position-type values over the same sessions: (wins, mean difference, p, beats)."""
    d = a - b
    p = skill.signflip_p(d)
    return int((d > 0).sum()), float(d.mean()), p, bool(p < 0.05 and d.mean() > 0)


def level(g, gf, orc, swap, eps):
    """Provisional claim level (SCORING.md section 7) and why."""
    ident = identity_of(g)
    pos_k, mot_k, gr_k = (k if ident else CLOUD_FOR[k] for k in (POS, MOT, GRASP))
    pos, mot = col(g, pos_k, eps), col(g, mot_k, eps)
    if pos is None or mot is None:
        return "—", "sessions missing"
    if not beats(pos, np.zeros_like(pos))[3] or mot.mean() <= 0:
        return "0", "no better than a frozen bear"
    gpos, gmot = col(gf, pos_k, eps), col(gf, mot_k, eps)
    if gpos is None or not (beats(pos, gpos)[3] and mot.mean() >= gmot.mean()):
        return "1", "beats no motion, not grasp-falloff"
    sw = col(swap, POS if ident else "chamfer_skill", eps) if swap else None
    if sw is None:
        return "1*", "beats grasp-falloff, but the C2 wrong-gripper control is missing"
    if (pos < 0).any() or ((pos - sw) > 0).sum() < 9:
        return "1", "beats grasp-falloff, but a session is below 0 or the action gap is not positive on 9 of 10"
    gr, opos, ogr = col(g, gr_k, eps), col(orc, POS, eps), col(orc, GRASP, eps)
    if ident and gr is not None and opos is not None and pos.mean() > opos.mean() and gr.mean() > ogr.mean():
        return "3", "position and grasped-region skill above oracle rigid"
    return "2", "beats grasp-falloff with every control in place"


def main():
    rows, label, oracle = load()
    order = [("baseline", m) for m in ORDER if ("baseline", m) in rows]
    order += sorted(k for k in rows if k[0] != "baseline" and not k[1].endswith(CONTROLS))
    gf, orc, static = (rows.get(("baseline", m), {}) for m in ("grasp_falloff", "oracle_rigid", "static"))
    out = ["# All routes: 163-bear, leave-one-session-out", "",
           "Generated by `scripts/compare_routes.py` from `results/` (baselines, `evaluate.py`) and",
           "`../routes/*/pred/*/` (route prediction files, `score_pred.py`). Rubric: `../routes/SCORING.md`.",
           "Skill = share of the no-motion error removed: 100% perfect, 0% = a bear frozen at frame 0, negative = worse",
           "than not moving. Headline = mean over all 10 sessions. Rows marked \"reads the truth\" are ceilings and",
           "controls, not predictors. A route without point identity reports Chamfer skill, cloud motion and grasp",
           "cover only; compare it with the same columns of the other rows.", ""]

    def name(k):
        return label[k] + (" (reads the truth)" if k in oracle and "reads the truth" not in label[k] and "ceiling" not in label[k] else "")

    # coverage and controls
    out += ["## Coverage", "", "| Row | identity | sessions | missing | C2 wrong gripper | C3 idle gripper |", "|---|---|---|---|---|---|"]
    for k in order:
        g = rows[k]
        miss = [e for e in ALL if e not in g]
        ctrl = ["—" if k in oracle else f"{len(rows.get((k[0], k[1] + c), {}))} of 10" for c in CONTROLS]
        out.append(f"| {name(k)} | {'yes' if identity_of(g) else 'no'} | {len(g)} | {', '.join(map(str, miss)) or '—'} | {ctrl[0]} | {ctrl[1]} |")

    # headline table
    out += ["", "## Headline: all 10 sessions", "",
            "Mean over sessions. *vs no motion* and *vs grasp-falloff*: sessions won of 10, mean difference in position",
            "skill (Chamfer skill without identity) and the exact two-sided paired sign-flip p (section 5). *Action gap* =",
            "position skill with the right gripper minus with the next session's (C2): mean, and sessions where it is",
            "positive. *Idle drift* = mean displacement at the last frame with the gripper held still (C3).", "",
            "| Row | " + " | ".join(c for c, _ in HEAD_COLS) + " | sessions below 0 | C2 action gap | C3 idle drift (mm) | vs no motion | vs grasp-falloff | level (provisional) |",
            "|---|" + "---|" * (len(HEAD_COLS) + 6)]
    for k in order:
        g = rows[k]
        ident = identity_of(g)
        cells = [pct(None if (v := col(g, c, ALL)) is None else v.mean(), c != "hit50") for _, c in HEAD_COLS]
        pk = POS if ident else "chamfer_skill"
        pos = col(g, pk, ALL)
        below = "—" if pos is None else f"{int((pos < -1e-9).sum())} of 10"
        swap, idle = rows.get((k[0], k[1] + ".swap")), rows.get((k[0], k[1] + ".idle"))
        sw = col(swap, pk, ALL) if swap else None
        gap = "—" if sw is None or pos is None else f"{100 * (pos - sw).mean():+.0f} pts, {int(((pos - sw) > 0).sum())} of 10"
        dr = col(idle, "last_disp_mean_mm", ALL) if idle else None
        drift = "—" if dr is None else f"{dr.mean():.1f}"
        vs = []
        for ref, refname in ((static, "static"), (gf, "grasp_falloff")):
            r = col(ref, pk, ALL)
            if pos is None or r is None or k == ("baseline", refname):
                vs.append("—")
            else:
                w, d, p, _ = beats(pos, r)
                vs.append(f"{w} of 10, {100 * d:+.0f} pts, p = {p:.3f}")
        lv = "ceiling" if k in oracle else ("—" if k == ("baseline", "static") else "{} ({})".format(*level(g, gf, orc, swap, ALL)))
        out.append(f"| {name(k)} | " + " | ".join(cells) + f" | {below} | {gap} | {drift} | {vs[0]} | {vs[1]} | {lv} |")

    # per mode (description only)
    short = [("position", POS), ("motion", MOT), ("end state", "end_skill"), ("grasped region", GRASP),
             ("Chamfer skill", "chamfer_skill"), ("cloud motion", "cloud_motion_skill")]
    for title, mode in (("One-arm (sessions 0–4)", "onearm"), ("Two-arm (sessions 5–9)", "twoarm")):
        eps = d360.MODES[mode]
        out += ["", f"## {title}: description only (5 sessions cannot reach p < 0.05)", "",
                "| Row | " + " | ".join(c for c, _ in short) + " |", "|---|" + "---|" * len(short)]
        for k in order:
            out.append(f"| {name(k)} | " + " | ".join(pct(None if (v := col(rows[k], c, eps)) is None else v.mean()) for _, c in short) + " |")

    # per session
    for title, key in (("Position skill (Chamfer skill without identity)", POS), ("Motion skill (cloud motion without identity)", MOT)):
        out += ["", f"## {title} per session", "", "| Row | " + " | ".join(f"s{e}" for e in ALL) + " | mean [approx. 95% interval] |",
                "|---|" + "---|" * (len(ALL) + 1)]
        for k in order:
            g = rows[k]
            kk = key if identity_of(g) else CLOUD_FOR[key]
            v = [g[e].get(kk) if e in g else None for e in ALL]
            m = "—"
            if None not in v:
                lo, hi = skill.boot_ci(v)
                m = f"{100 * np.mean(v):+.0f}% [{100 * lo:+.0f}, {100 * hi:+.0f}]"
            out.append(f"| {name(k)} | " + " | ".join(pct(x) for x in v) + f" | {m} |")

    # separate claims
    out += ["", "## Separate claims (section 7)", "",
            "| Row | resting shape: end-state skill above 0 | timing: M3r within ±100 ms | rollout time per session (s), hardware |",
            "|---|---|---|---|"]
    for k in order:
        g = rows[k]
        end = col(g, "end_skill", ALL)
        m3r = [g[e].get("m3r_onset_ms") for e in ALL if e in g]
        ok = sum(1 for x in m3r if x is not None and abs(x) <= 100)
        rt = col(g, "m6_runtime_s", ALL)
        hw = next(iter(g.values())).get("hardware", "—")
        out.append(f"| {name(k)} | {'—' if end is None else f'{int((end > 0).sum())} of 10 sessions, mean {pct(end.mean())}'} | "
                   f"{f'{ok} of {len(m3r)} sessions' if 'm3r_onset_ms' in next(iter(g.values())) else '—'} | "
                   f"{'—' if rt is None else f'{rt.mean():.2g}'}, {hw} |")

    # old cm metrics
    out += ["", "## cm metrics (secondary; never quoted without the static row)", "",
            "Mean over all 10 sessions, in cm. M1, M7 and M4 need point identity; M2 and M8 do not.", "",
            "| Row | " + " | ".join(c for c, _ in CM_COLS) + " |", "|---|" + "---|" * len(CM_COLS)]
    for k in order:
        out.append(f"| {name(k)} | " + " | ".join("—" if (v := col(rows[k], c, ALL)) is None else f"{v.mean():.2f}" for _, c in CM_COLS) + " |")

    path = ROOT / "out" / "routes.md"
    path.write_text("\n".join(out) + "\n")
    print("wrote", path, f"({len(order)} rows)")


if __name__ == "__main__":
    main()
