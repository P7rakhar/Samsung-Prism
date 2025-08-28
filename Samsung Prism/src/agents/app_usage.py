from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.ensemble import IsolationForest

from .base import AgentBase, AgentConfig


class AppUsageAgent(AgentBase):
    """Simulates app usage: session length, switch rate, foreground entropy."""

    def __init__(self, config: AgentConfig):
        super().__init__(config)
        self._model: IsolationForest | None = None

    def collect(self) -> Dict[str, Any]:
        session_len = self._rng.normal(120, 30)
        switch_rate = self._rng.normal(0.1, 0.03)
        entropy = self._rng.normal(1.2, 0.2)
        if self._rng.random() < 0.02:
            session_len = self._rng.normal(10, 5)
            switch_rate = self._rng.normal(0.8, 0.1)
            entropy = self._rng.normal(3.0, 0.2)
        return {"session_len": session_len, "switch_rate": switch_rate, "entropy": entropy}

    def featurize(self, raw: Dict[str, Any]) -> np.ndarray:
        return np.array([raw["session_len"], raw["switch_rate"], raw["entropy"]], dtype=float)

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




