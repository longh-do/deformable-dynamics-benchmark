"""Benchmark models (PLAN.md section 5).

Every model has `name`, `label`, `oracle`, `fit(train_sessions) -> params` and
`rollout(start, gripper) -> (T, N, 3)`; `Model(**params)` rebuilds a fitted model.
Oracle models (oracle = True) also receive the true points: they are ceilings, not predictors.
Tests: tests/test_models.py.
"""
from .grasp_falloff import GraspFalloff
from .oracle_rigid import OracleRigid
from .pivot_falloff import PivotFalloff
from .reference import BodyShift, MeanPose, TruthNoise
from .rigid_follow import RigidFollow
from .static import Static

MODELS = {m.name: m for m in (Static, RigidFollow, OracleRigid, GraspFalloff, PivotFalloff, MeanPose, BodyShift, TruthNoise)}
