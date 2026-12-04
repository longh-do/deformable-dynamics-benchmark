# Scoring rubric for the bear benchmark (2026-12-04)

Written by the planning thread. It replaces the "Metrics", "Numbers to beat" and "How routes are
judged" parts of the first contract. Every route is judged by this file. Evidence and sources:
`../deform360/reports/Benchmarking deformable dynamics error.md` (research report) and
`../deform360/research_notes/Benchmarking deformable dynamics error/measurements_on_the_bear.md`
(measurements on our own data).

## 1. Why the old headline is retired

The old headline was M1: mean distance between predicted and true point, over every point and every
frame, in cm. Under it a bear that **never moves** scored 1.86 cm and the best simple model 1.38 cm,
which reads as "both about right". It is not: at the peak of session 4 the real bear is on average
10 cm from where the frozen prediction leaves it (single points 16.9 cm). The average is small only
because about a quarter of all point-frames barely move. Three traps were measured:

| Trap | Evidence on our data |
|---|---|
| An absolute error in cm says nothing without the no-motion number next to it | static 1.86 cm, grasp-falloff 1.38 cm, best possible rigid motion 0.49 cm (one-arm) |
| Dividing by the true motion is still not enough: a bear **frozen in an average displaced pose** matches the best simple model | frozen at the time-average pose removes 16% of the no-motion error; grasp-falloff removes 19% |
| Fixed-distance thresholds reward not moving | a frozen bear gets 50% of moving points "within 2 cm" |
| Chamfer hides most of a frozen bear's error | static: Chamfer 0.71 cm, true mean point error 2.11 cm |

The same failure is documented elsewhere: a frozen pose beat published human-motion predictors
(2017), a static baseline tied learned 3D point trackers, and LiDAR scene flow replaced its
leaderboard metric in 2024 with one where a zero-motion predictor scores exactly 1.0 and a perfect
one 0.0. None of the deformable-dynamics papers we compare against prints a no-motion row.

## 2. The scores

Every score is a **skill**: the share of the no-motion prediction's error that the model removes.

    skill = 1 − (model's error) / (error of a bear that never moves)

100% is perfect, 0% is no better than a frozen bear, negative is worse than not moving at all.
Errors are summed over points and frames first, then divided (a ratio of sums; per-point ratios
blow up where a point barely moves). One number per test session, then the plain mean over sessions.

Notation: `g_i(t)` true position of tracked point i at frame t, `p_i(t)` predicted, scoring window
`W = [w0, T)` with `w0 = max(0, near − 15)` as before (`metrics.window`), 30 fps.

### 2a. Headline pair (models with point identity)

| Score | Model's error | No-motion error | What a frozen bear gets |
|---|---|---|---|
| **Position skill** `pos_skill` | `Σ_{t∈W, i} ‖p_i(t) − g_i(t)‖` | `Σ ‖g_i(t) − g_i(0)‖` | 0% if frozen at frame 0; up to +16% on average (+48% on one session) if frozen in a well-chosen other pose |
| **Motion skill** `motion_skill` | `Σ_{t∈[w0, T−30), i} ‖Δp_i(t) − Δg_i(t)‖`, with `Δx(t) = x(t + 30) − x(t)` (motion over 1 s) | `Σ ‖Δg_i(t)‖` | exactly 0%, whatever pose it is frozen in |

Both are always reported side by side. Position skill says where the bear is; motion skill says
whether the prediction actually moves the way the bear moves. A model needs both: a frozen or
blurred "average" prediction can collect position skill but gets no motion skill, and a model that
moves correctly but drifts gets motion skill without position skill.

Why a 1 s step: at 0.33 s, 1 mm of noise on a perfect prediction already costs 52 points; at 1 s it
costs 19. Motion skill punishes late motion twice (absent where it should be, present where it
should not): the truth delayed by 0.33 s scores +45%, by 1 s −29%. That is intended, and it is why
timing is also reported separately (M3r, below).

### 2b. Breakdowns (same formula as position skill, restricted)

| Score | Restricted to | Why |
|---|---|---|
| `peak_skill` | the single frame where the true displacement summed over points is largest | the moment the old average hid |
| `end_skill` | the last 20 frames | does the model predict the shape the bear is left in |
| `grasp_skill` | the 5% of points with the largest peak true displacement (the grasped limb) | where the deformation is |
| per phase | frames of `held` and of `after_release` (`metrics.window`) | separates dragging from resting |
| skill over time | each frame separately; plot only frames whose mean true displacement exceeds 1 mm | shows where a rollout goes wrong |

Also report:

- `hit50`, `hit25`: among moving point-frames (true displacement from frame 0 over 5 mm), the share
  whose error is under 50% (25%) of that point's own true displacement. A bear frozen at frame 0
  gets 0%. Never use a fixed-distance threshold.
- `still_err_mm`: mean error on the other point-frames (true displacement ≤ 5 mm), in mm, not
  normalised. This is invented motion and drift. Static 1.7 mm, grasp-falloff 2.6 mm.
- `motion_amount`: predicted displacement summed over moving point-frames divided by the true one
  (1.0 = the right amount of motion; grasp-falloff 0.65).
- M3r onset timing (ms), as defined in `../deform360/PLAN.md` section 4.

### 2c. Scores that need no point identity (reported by every route)

Chamfer here always means the M2 definition: per frame,
`0.5 · (mean_i min_j ‖a_i − b_j‖ + mean_j min_i ‖b_j − a_i‖)`, unsquared, in metres.
Published "Chamfer" numbers use at least five other definitions and are not comparable with ours.

| Score | Formula | Catches | Blind to |
|---|---|---|---|
| `chamfer_skill` | `1 − Σ_t CD(pred(t), g(t)) / Σ_t CD(g(0), g(t))` | wrong motion (wrong-gripper rollout: −21%) | a frozen average pose (+11%); which point went where |
| `cloud_motion_skill` | `1 − Σ_t CD(pred(t+30), g(t+30)) / Σ_t CD(pred(t), g(t+30))` | any frozen prediction (exactly 0%) | wrong motion (wrong-gripper rollout: +3%) |
| `grasp_cover_skill` | as `chamfer_skill`, one direction only: each true grasped-region point to its nearest predicted point | a missing or misplaced limb | extra predicted points |

A route whose output has no identity is judged on `chamfer_skill` and `cloud_motion_skill`
together, plus `grasp_cover_skill`. It must also report its **representation floor**: the same
scores for the true frames passed through its own encoder and decoder (no dynamics). Chamfer-based
skills are compressed compared with the identity-based ones (best rigid motion: +50% Chamfer skill
against +65% position skill), so compare routes with each other only on the same column.
`cloud_motion_skill` is our own construction, checked only on the sanity battery (section 6).

### 2d. Old metrics

M1, M2, M4, M5, M7 and M8 in cm stay as secondary columns for continuity. A cm number is never a
headline and is never quoted without the static model's value for the same quantity next to it.

## 3. Reference ladder (required rows in every results table)

Mean over all 10 sessions. Rows marked "reads the truth" are ceilings or controls, not predictors.

| Row | position | motion | peak | end state | grasped region | hit50 | Chamfer skill | cloud motion |
|---|---|---|---|---|---|---|---|---|
| No motion (frozen at frame 0) | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| Frozen at the time-average true pose (reads the truth) | +16% | 0% | — | +16% | — | 29% | +11% | 0% |
| Rigid-follow | +9% | +9% | +26% | −42% | +25% | 15% | +10% | +8% |
| **Grasp-falloff (the simple baseline to beat)** | **+19%** | **+21%** | +34% | −3% | +45% | 16% | +20% | +16% |
| Best whole-body shift (reads the truth) | +38% | +42% | — | +28% | — | 40% | +30% | +20% |
| **Best rigid motion, "oracle rigid" (reads the truth; ceiling for any rigid-pose state)** | **+65%** | **+66%** | +75% | +56% | +55% | 72% | +50% | +37% |
| Truth + 1 mm noise (rough measurement ceiling; tracking noise is about 0.5 mm) | +91% | +81% | — | +89% | — | 100% | +74% | +68% |

Position skill per session (it varies a lot, so always show all 10):

| | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Rigid-follow | −21% | +5% | −13% | +31% | +23% | +5% | +2% | +10% | +33% | +16% | +9% |
| Grasp-falloff | −10% | +19% | +8% | +43% | +32% | +16% | +12% | +17% | +25% | +28% | +19% |
| Oracle rigid | +43% | +67% | +54% | +78% | +86% | +44% | +75% | +55% | +82% | +63% | +65% |

What this already says about the existing work: the best simple model removes a fifth of the
no-motion error, is worse than a frozen bear on session 0, and does not predict the resting shape at
all (end state −3%). About a third of the bear's motion is deformation that no rigid pose can
express (oracle rigid +65%).

## 4. Controls every route runs for its headline variant

A result without these is not judged.

| Control | How | Report | Reading |
|---|---|---|---|
| C1 start state | frame 0 of the prediction against `P[0]` | max deviation (identity) or Chamfer at frame 0 (no identity) | must be 0, or the representation floor |
| C2 wrong gripper | roll out test session k's start state under the gripper trajectory of the **next session of the same mode** (0→1 … 4→0, 5→6 … 9→5), cut or padded by holding its last pose; score against session k's truth; save as variant `<variant>.swap` | all scores; **action gap** = position skill with the right gripper minus with the wrong one | the score must drop. Grasp-falloff: +19% → −27%, gap 46 points. A gap near zero means the model ignores the gripper |
| C3 idle gripper | gripper held at its frame-0 pose for the whole session; save as `<variant>.idle` | mean and 95th-percentile displacement from frame 0 at the last frame, in mm | the bear must stay put; a mean over 2 mm needs an explanation (drift, settling) |
| C4 representation floor | the route's state fitted to, or its autoencoder run on, the true frames | all scores | the best this representation could ever score |
| C5 seeds (trained models) | three training seeds for the headline fold set | every seed's scores | headline = mean of seeds, never the best seed |

## 5. Statistics with 10 sessions

- Always print the per-session table (10 columns) for position and motion skill.
- Headline = mean over all 10 sessions. One-arm and two-arm means are shown, but as description
  only: with 5 sessions an exact paired test cannot go below p = 0.0625, so no claim can rest on one
  mode alone.
- "A beats B" means: A's position skill is higher than B's on the same 10 sessions with an exact
  two-sided paired sign-flip p below 0.05 (a plain sign test needs 9 wins of 10), **and** A's mean
  motion skill is not lower than B's. Report wins of 10, the mean difference and p.
- The folds share training sessions, so these p-values are optimistic. Treat p just under 0.05 as
  weak evidence and say how many sessions carried it.
- A bootstrap interval of the mean over 10 sessions may be shown, labelled approximate.

Examples on the existing rows: grasp-falloff against no motion, 9 wins of 10, p = 0.006.
Rigid-follow against no motion, mean +9% with an approximate 95% interval of −1% to +19%: not
shown to beat a frozen bear.

## 6. Protocol rules (a broken rule makes the result invalid)

1. The test session is never used for fitting, tuning, normalisation statistics, early stopping,
   picking a checkpoint or hyper-parameter, or picking which variant to headline. Such choices use
   training sessions only (for example an inner leave-one-out).
2. The headline variant is named in the route's `PLAN.md` **before** its test scores are computed,
   and every variant ever scored on test sessions stays in the results table. No best-of-several.
3. All tracked points of the session are scored at every frame of the window. No dropping of
   points, frames or sessions, and no NaN in an identity prediction.
4. Open loop from frame 0 for the whole session. Anything else (true history frames, starting at the
   grasp, teacher forcing) is a separately labelled variant and is not the headline.
5. Videos shown as evidence are session 4 (largest motion) **and** the route's worst session by
   position skill, real next to predicted. Never only the best one.
6. No comparison with a published number unless its exact metric definition is stated and a
   no-motion row exists for it.
7. The scorer itself is tested: the sanity battery (truth 100%, no motion 0% on every skill, any
   frozen pose 0% motion skill and 0% cloud motion skill, half the motion 50%, wrong gripper below
   right gripper) must pass before any route's number is trusted.

## 7. What a result may be claimed to show

| Level | Requirement | May be claimed |
|---|---|---|
| Invalid | a rule of section 6 is broken or a control of section 4 is missing | nothing |
| 0 No skill | does not beat the no-motion row (section 5 rule), or mean motion skill ≤ 0 | "no better than a frozen bear" |
| 1 Some skill | beats no motion, does not beat grasp-falloff | "moves the bear in the right direction; no better than the two-number baseline" |
| 2 Beats the simple baseline | beats grasp-falloff; no session with position skill below 0; action gap positive on at least 9 of 10 sessions | "predicts the bear's motion better than simple kinematics" |
| 3 Captures deformation | position skill **and** grasped-region skill beat oracle rigid (+65%, +55%) | "models non-rigid motion: better than the best possible rigid pose" |

Separate claims, each with its own test:

- "Predicts the resting shape": end-state skill beats the no-motion row. No existing model does.
- "Right timing": M3r onset within ±100 ms on at least 9 of 10 sessions.
- "Fast enough": rollout time against real time, with hardware.

For a route without point identity, read "position skill" as `chamfer_skill`, "motion skill" as
`cloud_motion_skill` and "grasped-region skill" as `grasp_cover_skill`, compared with the same
columns of the reference rows, and add its representation floor next to every number. Level 3 can
only be claimed with point identity (for example by carrying the tracked points through the model).

## 8. Who builds what

- **Worker 1 (benchmark owner)** implements the shared scorer for this rubric in `../deform360/`
  (tasks 1b.6a–c in `../deform360/PLAN.md`), with unit tests and the sanity battery, plus helper
  functions that return the C2 and C3 gripper trajectories so that every route uses the same ones.
- `judge/` holds a **prototype** written by the planning thread while measuring the scores
  (`score.py`, `battery.py`, `SCOREBOARD.md`, `BATTERY.md`). It is a reference and an independent
  cross-check, not the shared scorer: worker 1's scorer must reproduce its numbers to within half a
  percentage point, or explain the difference. It does not yet compute `cloud_motion_skill`,
  per-phase skills, the C3 control or M3r.
- **Every other worker** writes prediction files (format in `README.md`), runs controls C1–C5, and
  reports the columns of section 3 with the reference rows next to its own.
