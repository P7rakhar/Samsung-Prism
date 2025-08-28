from __future__ import annotations

import time
from pathlib import Path

from .agents import AgentConfig, TouchAgent, TypingAgent, AppUsageAgent, MovementAgent
from .coordinator import Coordinator, FusionConfig
from .storage import LocalStorage, StorageConfig


def main() -> None:
	storage = LocalStorage(StorageConfig(db_path=Path("./local_data/events.db")))

	agents = [
		TouchAgent(AgentConfig(name="touch", warmup_samples=30, random_seed=101)),
		TypingAgent(AgentConfig(name="typing", warmup_samples=30, random_seed=202)),
		AppUsageAgent(AgentConfig(name="app_usage", warmup_samples=30, random_seed=303)),
		MovementAgent(AgentConfig(name="movement", warmup_samples=30, random_seed=404)),
	]

	coord = Coordinator(agents, storage, FusionConfig(threshold=0.45))

	print("Streaming events. Press Ctrl+C to stop.")
	try:
		while True:
			res = coord.step()
			fused = res["fused"]
			alert = bool(res["alert"])
			per = {k: v for k, v in res.items() if k not in ("fused", "alert")}
			print(f"fused={fused:.3f} alert={alert} per-agent={per}")
			time.sleep(0.2)
	except KeyboardInterrupt:
		print("Stopped.")


if __name__ == "__main__":
	main()
