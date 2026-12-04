"""B0 static: the object never moves (the floor every model must beat)."""
import numpy as np


class Static:
    name, label, oracle = "static", "B0 static", False

    def fit(self, train):
        return {}

    def rollout(self, start, grip):
        return np.repeat(start.points[None], len(grip.tips), axis=0)
