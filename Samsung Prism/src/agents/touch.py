from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.ensemble import IsolationForest

from .base import AgentBase, AgentConfig


class TouchAgent(AgentBase):
    """Simulates touch gestures: speed, pressure, path variance."""

    def __init__(self, config: AgentConfig):
        super().__init__(config)
        self._model: IsolationForest | None = None

    def collect(self) -> Dict[str, Any]:
        # Normal behavior
        speed = self._rng.normal(0.8, 0.1)
        pressure = self._rng.normal(0.5, 0.08)
        path_var = self._rng.normal(0.3, 0.07)
        # Occasional anomaly spike
        if self._rng.random() < 0.02:
            speed = self._rng.normal(1.5, 0.2)
            pressure = self._rng.normal(0.1, 0.05)
            path_var = self._rng.normal(0.9, 0.1)
        return {"speed": speed, "pressure": pressure, "path_var": path_var}

    def featurize(self, raw: Dict[str, Any]) -> np.ndarray:
        return np.array([raw["speed"], raw["pressure"], raw["path_var"]], dtype=float)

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



