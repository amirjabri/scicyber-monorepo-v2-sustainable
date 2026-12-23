"""Tier 3 deterministic JSONL cassette recorder for $0 offline replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


class JsonlCassettePort:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def record(self, record: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(record), sort_keys=True) + "\n")

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
