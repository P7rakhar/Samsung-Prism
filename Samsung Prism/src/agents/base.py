from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class AgentConfig:
    name: str
    weight: float = 1.0
    warmup_samples: int = 100
    random_seed: int = 42


@dataclass
class AgentOutput:
    name: str
    score: float
    features: Dict[str, float]
    is_warmup: bool


class AgentBase:
    def __init__(self, config: AgentConfig):
        self.config = config
        self._rng = np.random.default_rng(config.random_seed)
        self._warmup_buffer: list[np.ndarray] = []
        self._is_fitted: bool = False

    def collect(self) -> Dict[str, Any]:  # simulate a sensor event
        raise NotImplementedError

    def featurize(self, raw: Dict[str, Any]) -> np.ndarray:
        raise NotImplementedError

    def fit_normal(self, features: np.ndarray) -> None:
        raise NotImplementedError

    def score(self, features: np.ndarray) -> float:
        raise NotImplementedError

    def step(self) -> AgentOutput:
        raw = self.collect()
        feat = self.featurize(raw)

        if not self._is_fitted:
            self._warmup_buffer.append(feat)
            if len(self._warmup_buffer) >= self.config.warmup_samples:
                feats = np.vstack(self._warmup_buffer)
                self.fit_normal(feats)
                self._is_fitted = True
                self._warmup_buffer.clear()
            return AgentOutput(
                name=self.config.name,
                score=0.0,
                features={f"f{i}": float(v) for i, v in enumerate(feat.tolist())},
                is_warmup=True,
            )

        s = float(self.score(feat))
        return AgentOutput(
            name=self.config.name,
            score=s,
            features={f"f{i}": float(v) for i, v in enumerate(feat.tolist())},
            is_warmup=False,
        )



