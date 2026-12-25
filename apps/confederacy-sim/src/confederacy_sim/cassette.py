"""Append-only JSONL session trace so dream-cycle NREM can mine human playthroughs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DEFAULT_SESSION_DIR = Path("sweeps/confederacy_sessions")


class SessionCassette:
    """Local Tier 3 counterpart of ``JsonlCassettePort`` (no cross-app imports)."""

    def __init__(self, path: str | Path | None = None) -> None:
        if path is None:
            path = DEFAULT_SESSION_DIR / "sessions.jsonl"
        self.path = Path(path)

    def record(self, record: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(record), sort_keys=True) + "\n")

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]


__all__ = ["DEFAULT_SESSION_DIR", "SessionCassette"]
