from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List

from .agents import AgentBase, AgentOutput
from .storage import LocalStorage


@dataclass
class FusionConfig:
	threshold: float = 1.5


class Coordinator:
	def __init__(self, agents: List[AgentBase], storage: LocalStorage, fusion: FusionConfig):
		self.agents = agents
		self.storage = storage
		self.fusion = fusion

	def _normalize(self, score: float) -> float:
		# Wider dynamic range to show movement in charts
		return max(0.0, min(5.0, score)) / 5.0

	def step(self) -> Dict[str, float]:
		ts_ms = int(time.time() * 1000)
		per_agent_scores: Dict[str, float] = {}
		total = 0.0
		warmup = False

		for agent in self.agents:
			out: AgentOutput = agent.step()
			warmup = warmup or out.is_warmup
			self.storage.log_features(ts_ms, out.name, out.features.items())
			self.storage.log_score(ts_ms, out.name, out.score)
			norm_s = self._normalize(out.score)
			per_agent_scores[out.name] = norm_s
			total += norm_s

		fused = total / max(1, len(self.agents))
		alert = (not warmup) and (fused >= self.fusion.threshold)
		return {"fused": fused, "alert": float(alert), **per_agent_scores}
