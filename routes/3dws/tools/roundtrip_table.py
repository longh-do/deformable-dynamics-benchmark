"""Tables of the autoencoder round trip, from what `modal run modal_app.py::roundtrip --name <run>` wrote.

    .venv/bin/python -m tools.roundtrip_table ae128 ae64      ->  out/roundtrip/summary.md (also printed)

Per run and session: M2 / M8 in mm of each readout over the scoring window, the occupancy agreement, and how the score
of the Gaussian readout changes with the number of points kept.
"""
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "out" / "roundtrip"
READOUTS = (
    ("input", "the dense cloud that went in (not a model output)"),
    ("gauss", "Gaussian centres, occupancy logit > 0 (released)"),
    ("gauss_cal", "Gaussian centres, occupancy logit > ln 20"),
    ("cells", "cell centres, logit > 0 (released)"),
    ("cells_cal", "cell centres, logit > ln 20"),
)


def table(runs):
    reports = {r: json.loads((OUT / f"{r}.json").read_text()) for r in runs}
    eps = list(next(iter(reports.values()))["sessions"])
    lines = ["# Autoencoder round trip of true frames", ""]
    lines += ["Scores against the tracked points over the scoring window, every 5th frame; M2 / M8 in mm. Each run trained on sessions " + ", ".join(map(str, next(iter(reports.values()))["train_sessions"])) + "."]
    for run, rep in reports.items():
        lines += ["", f"## `{run}`: builder `{rep['variant']}`, checkpoint of epoch {rep['epoch']}", ""]
        lines += ["| Readout | " + " | ".join(f"session {e} ({rep['sessions'][e]['role']})" for e in eps) + " | points per frame |", "|---|" + "---|" * (len(eps) + 1)]
        for key, name in READOUTS:
            cells = [f"{rep['sessions'][e][key]['m2_mm']:.2f} / {rep['sessions'][e][key]['m8_mm']:.2f}" for e in eps]
            lines.append(f"| {name} | " + " | ".join(cells) + f" | {rep['sessions'][eps[0]][key]['points']:,.0f} |")
        lines += ["", "| Finest-level occupancy against the input cloud's | " + " | ".join(f"session {e}" for e in eps) + " |", "|---|" + "---|" * len(eps)]
        for tag, name in (("", "logit > 0"), ("_cal", "logit > ln 20")):
            for k in ("iou", "recall", "precision"):
                lines.append(f"| {k}, {name} | " + " | ".join(f"{rep['sessions'][e][k + tag]:.3f}" for e in eps) + " |")
        lines.append("| encode + decode + head, ms per frame | " + " | ".join(f"{rep['sessions'][e]['encode_decode_ms']:.0f}" for e in eps) + " |")
        sizes = sorted((int(k[len("gauss_cal_") : -1]) for k in rep["sessions"][eps[0]] if k.startswith("gauss_cal_") and k.endswith("k")))
        if sizes:
            lines += ["", "| Gaussian centres kept per frame (random) | " + " | ".join(f"session {e}: logit > 0" for e in eps) + " | " + " | ".join(f"session {e}: logit > ln 20" for e in eps) + " |", "|---|" + "---|" * (2 * len(eps))]
            for n in sizes:
                row = [f"{rep['sessions'][e][f'gauss{tag}_{n}k']['m2_mm']:.2f} / {rep['sessions'][e][f'gauss{tag}_{n}k']['m8_mm']:.2f}" for tag in ("", "_cal") for e in eps]
                lines.append(f"| {n},000 | " + " | ".join(row) + " |")
            row = [f"{rep['sessions'][e]['gauss' + tag]['m2_mm']:.2f} / {rep['sessions'][e]['gauss' + tag]['m8_mm']:.2f}" for tag in ("", "_cal") for e in eps]
            lines.append("| all | " + " | ".join(row) + " |")
    text = "\n".join(lines) + "\n"
    (OUT / "summary.md").write_text(text)
    return text


if __name__ == "__main__":
    print(table(sys.argv[1:]))
