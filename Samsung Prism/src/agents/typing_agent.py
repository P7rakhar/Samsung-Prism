from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.ensemble import IsolationForest

from .base import AgentBase, AgentConfig


class TypingAgent(AgentBase):
    """Simulates typing rhythm: inter-key delay mean/std, burstiness."""

    def __init__(self, config: AgentConfig):
        super().__init__(config)
        self._model: IsolationForest | None = None

    def collect(self) -> Dict[str, Any]:
        mean_delay = self._rng.normal(0.18, 0.03)
        std_delay = abs(self._rng.normal(0.05, 0.01))
        burstiness = self._rng.normal(0.4, 0.1)
        if self._rng.random() < 0.02:
            mean_delay = self._rng.normal(0.05, 0.01)
            std_delay = self._rng.normal(0.20, 0.05)
            burstiness = self._rng.normal(0.9, 0.05)
        return {"mean_delay": mean_delay, "std_delay": std_delay, "burst": burstiness}

    def featurize(self, raw: Dict[str, Any]) -> np.ndarray:
        return np.array([raw["mean_delay"], raw["std_delay"], raw["burst"]], dtype=float)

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



