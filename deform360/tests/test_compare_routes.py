"""Synthetic checks for the claim levels and statistics in scripts/compare_routes.py (SCORING.md sections 5, 7).

Usage: .venv/bin/python -I tests/test_compare_routes.py   (also runs under pytest)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import compare_routes as C

EPS = C.ALL  # the 10 sessions


def row(pos, mot=None, grasp=None, identity=True):
    """{session: record} with the given per-session values (scalars are repeated)."""
    val = lambda v: np.broadcast_to(np.asarray(v, float), (10,))
    pos, mot = val(pos), val(pos if mot is None else mot)
    grasp = val(pos if grasp is None else grasp)
    keys = ("pos_skill", "motion_skill", "grasp_skill") if identity else ("chamfer_skill", "cloud_motion_skill", "grasp_cover_skill")
    return {e: dict(zip(keys, (float(pos[i]), float(mot[i]), float(grasp[i]))), identity=identity) for i, e in enumerate(EPS)}


GF = row(0.19, 0.21, 0.45)
ORACLE = row(0.65, 0.66, 0.55)
NOISE = 0.01 * np.array([1, -1, 2, -2, 1, -1, 2, -2, 1, -1])


def test_levels():
    level = lambda g, swap: C.level(g, GF, ORACLE, swap, EPS)[0]
    assert level(row(0.005 + NOISE), row(-0.2)) == "0"  # not shown to beat a frozen bear (signs mixed)
    assert level(row(0.3, mot=-0.01), row(-0.2)) == "0"  # moves the wrong way overall
    assert level(row(0.15 + NOISE), row(-0.2)) == "1"  # beats no motion, not grasp-falloff
    assert level(row(0.3), None) == "1*"  # would be 2, but the C2 control is missing
    assert level(row(0.3), row(-0.2)) == "2"
    assert level(row(0.3, mot=0.2), row(-0.2)) == "1"  # higher position skill but less motion skill than grasp-falloff
    assert level(row(0.3), row(0.3 + NOISE)) == "1"  # action gap positive on only 5 of 10 sessions
    below = 0.5 + np.r_[-0.55, np.zeros(9)]  # clearly beats grasp-falloff (p = 0.004), but session 0 is below 0
    assert C.beats(below, np.full(10, 0.19))[3]
    assert level(row(below, mot=0.3), row(-0.5)) == "1"  # one session below 0
    assert level(row(0.7, grasp=0.6), row(-0.2)) == "3"
    assert level(row(0.7, grasp=0.5), row(-0.2)) == "2"  # grasped region not above oracle rigid
    # without identity the Chamfer-based columns stand in, and level 3 cannot be claimed
    gf_cloud = row(0.2, 0.16, 0.56, identity=False)
    assert C.level(row(0.7, 0.5, 0.9, identity=False), gf_cloud, ORACLE, row(0.0, identity=False), EPS)[0] == "2"


def test_beats_uses_exact_sign_flip():
    w, d, p, ok = C.beats(np.full(10, 0.3), np.full(10, 0.2))
    assert w == 10 and np.isclose(d, 0.1) and np.isclose(p, 2 / 1024) and ok
    w, d, p, ok = C.beats(0.2 + NOISE, np.full(10, 0.2))
    assert w == 5 and p == 1.0 and not ok


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} tests passed")
