"""Phase 5: append-only Self-Improvement Memory (SIM) archive.

Every dream-cycle candidate (kept, rejected or failed) is recorded so later REM
cycles never repeat a broken tweak.  ``rejected`` / ``failed`` records are
permanently retained; only superseded ``kept`` proposals are pruned at epoch
boundaries (Sacred Unmaking compaction).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

SIM_RECORD_FIELDS: tuple[str, ...] = (
    "run_id",
    "parent_commit",
    "timestamp_utc",
    "failure_cluster",
    "proposed_diff",
    "d_in_metrics",
    "d_out_metrics",
    "jepa_surprise_delta",
    "mean_contraction_ratio",
    "verdict",
)
VALID_VERDICTS: frozenset[str] = frozenset(
    {"proposed", "kept", "rejected", "failed", "pruned"}
)
PERMANENT_VERDICTS: frozenset[str] = frozenset({"rejected", "failed"})


def canonical_line(record: Mapping[str, Any]) -> str:
    return json.dumps(
        dict(record), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )


def validate_sim_record(record: Mapping[str, Any]) -> dict[str, Any]:
    missing = [field for field in SIM_RECORD_FIELDS if field not in record]
    extra = [field for field in record if field not in SIM_RECORD_FIELDS]
    if missing or extra:
        raise ValueError(f"SIM record fields mismatch: missing={missing} extra={extra}")
    verdict = record["verdict"]
    if verdict not in VALID_VERDICTS:
        raise ValueError(f"invalid SIM verdict: {verdict!r}")
    return dict(record)


def append_sim_record(path: str | Path, record: Mapping[str, Any]) -> dict[str, Any]:
    payload = validate_sim_record(record)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(canonical_line(payload) + "\n")
    return payload


def read_ledger(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.exists():
        return []
    return [
        json.loads(line)
        for line in target.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def prune_records(records: Iterable[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Compact superseded ``kept`` proposals; never prune rejected/failed rows."""
    items = [dict(record) for record in records]
    latest_kept_per_cluster: dict[str, int] = {}
    for index, record in enumerate(items):
        if record.get("verdict") == "kept":
            latest_kept_per_cluster[str(record.get("failure_cluster", ""))] = index
    pruned = 0
    for index, record in enumerate(items):
        if record.get("verdict") != "kept":
            continue
        cluster = str(record.get("failure_cluster", ""))
        if latest_kept_per_cluster.get(cluster) != index:
            record["verdict"] = "pruned"
            pruned += 1
    return items, pruned


def compact_ledger(path: str | Path) -> tuple[list[dict[str, Any]], int]:
    """Rewrite the ledger with pruned superseded kept proposals."""
    target = Path(path)
    records, pruned = prune_records(read_ledger(target))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "".join(canonical_line(record) + "\n" for record in records),
        encoding="utf-8",
    )
    return records, pruned


__all__ = [
    "PERMANENT_VERDICTS",
    "SIM_RECORD_FIELDS",
    "VALID_VERDICTS",
    "append_sim_record",
    "canonical_line",
    "compact_ledger",
    "prune_records",
    "read_ledger",
    "validate_sim_record",
]
