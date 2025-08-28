from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.ensemble import IsolationForest

from .base import AgentBase, AgentConfig


class MovementAgent(AgentBase):
    """Simulates movement: steps per minute, gyro variance, stationary ratio."""

    def __init__(self, config: AgentConfig):
        super().__init__(config)
        self._model: IsolationForest | None = None

    def collect(self) -> Dict[str, Any]:
        steps = self._rng.normal(60, 15)
        gyro_var = self._rng.normal(0.2, 0.05)
        stationary = self._rng.normal(0.5, 0.1)
        if self._rng.random() < 0.02:
            steps = self._rng.normal(0, 1)
            gyro_var = self._rng.normal(2.0, 0.3)
            stationary = self._rng.normal(0.99, 0.01)
        return {"steps": steps, "gyro_var": gyro_var, "stationary": stationary}

    def featurize(self, raw: Dict[str, Any]) -> np.ndarray:
        return np.array([raw["steps"], raw["gyro_var"], raw["stationary"]], dtype=float)

    def fit_normal(self, features: np.ndarray) -> None:
        self._model = IsolationForest(
            n_estimators=50,
            contamination=0.05,
            random_state=self.config.random_seed,
        ).fit(features)

    def score(self, features: np.ndarray) -> float:
        assert self._model is not None
        s = -float(self._model.score_samples(features.reshape(1, -1))[0])
        return max(0.0, s)




