from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple


@dataclass
class StorageConfig:
    db_path: Path


class LocalStorage:
    def __init__(self, config: StorageConfig):
        self.config = config
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        self.config.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.config.db_path) as conn:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    ts INTEGER,
                    agent TEXT,
                    feature TEXT,
                    value REAL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS scores (
                    ts INTEGER,
                    agent TEXT,
                    score REAL
                )
                """
            )
            conn.commit()

    def log_features(self, ts_ms: int, agent: str, items: Iterable[Tuple[str, float]]) -> None:
        with sqlite3.connect(self.config.db_path) as conn:
            cur = conn.cursor()
            cur.executemany(
                "INSERT INTO events (ts, agent, feature, value) VALUES (?, ?, ?, ?)",
                [(ts_ms, agent, k, float(v)) for k, v in items],
            )
            conn.commit()

    def log_score(self, ts_ms: int, agent: str, score: float) -> None:
        with sqlite3.connect(self.config.db_path) as conn:
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO scores (ts, agent, score) VALUES (?, ?, ?)",
                (ts_ms, agent, float(score)),
            )
            conn.commit()




