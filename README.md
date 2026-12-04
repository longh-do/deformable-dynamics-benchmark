# Deformable dynamics benchmark

Work in progress. A benchmark for models that predict how a soft object moves when a robot gripper
handles it, plus two modelling routes that are scored on it.

## The task

- Object: the teddy bear `163-bear` from the Deform360 dataset. 10 recorded sessions (0–4 with one
  arm, 5–9 with two arms), about 9,950 tracked points each, 306–351 frames at 30 fps.
- A model sees the bear's points at frame 0 and the full gripper trajectory, and predicts every later
  frame open loop.
- Evaluation is leave-one-session-out within each mode: a model is fitted on four sessions and tested
  on the fifth.

## Scoring

The rubric is in [routes/SCORING.md](routes/SCORING.md). The headline numbers are skill scores:

    skill = 1 − (model error) / (error of a bear that never moves)

100% is perfect, 0% is no better than a frozen bear, negative is worse than not moving. Position skill
uses point positions; motion skill uses displacements over 1 s steps, so any frozen pose scores
exactly 0%. The rubric also defines controls (wrong gripper, idle gripper, start state) and scores for
models that output a point cloud without point identity.

Reference rows, mean over the 10 sessions:

| Row | Position skill | Motion skill |
|---|---|---|
| No motion | 0% | 0% |
| Rigid-follow baseline | +9% | +9% |
| Grasp-falloff baseline | +19% | +21% |
| Oracle rigid (reads the truth; ceiling for rigid models) | +65% | +66% |

## Layout

| Path | What |
|---|---|
| `deform360/scripts/` | Session loader (`d360.py`), cm metrics (`metrics.py`), skill scores (`skill.py`), baselines (`models/`), evaluation runner (`evaluate.py`), scorer for prediction files (`score_pred.py`), route comparison (`compare_routes.py`) |
| `deform360/tests/` | Tests of the metrics, skill scores, baselines and prediction-file scorer |
| `routes/SCORING.md` | The scoring rubric |
| `routes/judge/` | A prototype scorer kept as an independent cross-check of the shared scorer |
| `routes/nodes/` | A compact control-node state for the bear (how many numbers its pose needs), and an autoregressive predictor in that state |
| `routes/3dws/` | A port of the 3D World Simulator (arXiv 2611.04492) to the bear, run on Modal GPUs |
| `routes/3dws/vendor/3d-world-simulator/` | The 3D World Simulator's released code, an unmodified copy of `jwang771/3d-world-simulator` at commit `e17a08a` (MIT licence, see its `LICENSE`). The port imports it and never edits it |

Some files refer to planning notes and to a third route that are not part of this repository.

## Prediction files

A route writes one file per test session, `routes/<route>/pred/<variant>/<mode>_test<k>.npz`, and
scores it from `deform360/` with:

    python -I scripts/score_pred.py ../routes/<route>/pred/<variant>/<mode>_test<k>.npz

The file format is described at the top of `deform360/scripts/score_pred.py`.
