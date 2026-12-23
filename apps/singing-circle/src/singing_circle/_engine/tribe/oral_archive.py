"""SQLite oral archive: sealed tablets, epochs, and the Trecena Kiln Gate.

The archive is the *only* thing that survives a generation, so it stores the
canonical payload of each tablet verbatim. Loading reconstructs the frozen
dataclass field-for-field, which is what lets Generation II inherit an artefact
rather than a re-derivation of one.

The 13-day Trecena gate is the second half of the Kiln Gate: a window must show
at least 10 improving days, at least 0.04 of net growth, and a mean ``d_eff``
above 2.4 before anything can be fired at all.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path
from typing import Any, Self

from singing_circle.daykeeper.protocol import ClayTablet

#: The Trecena window is exactly thirteen days.
TRECENA_DAYS = 13
#: Bumped whenever the SQLite layout changes; ``schema_migrations`` records it.
SCHEMA_VERSION = 1


class KilnGateError(RuntimeError):
    """Raised when a Trecena window is not good enough to fire a tablet."""


def evaluate_trecena(
    n_series: Sequence[float],
    d_eff_series: Sequence[float],
    min_positive_days: int = 10,
    min_net_growth: float = 0.04,
    min_d_eff: float = 2.40,
) -> tuple[bool, str]:
    """Judge a thirteen-day window.

    Args:
        n_series: Concrescence ``N`` for each of the thirteen days.
        d_eff_series: Participation ratio for the same days.
        min_positive_days: Improving days required (default 10 of 13).
        min_net_growth: Minimum ``N(last) - N(first)`` (default 0.04).
        min_d_eff: Minimum mean ``d_eff`` (default 2.40).

    Returns:
        ``(ok, reason)``. ``reason`` is ``"ok"`` when the window passes.
    """
    if len(n_series) != TRECENA_DAYS or len(d_eff_series) != TRECENA_DAYS:
        return False, (
            f"Trecena window must be exactly {TRECENA_DAYS} days "
            f"(got {len(n_series)} N, {len(d_eff_series)} d_eff)"
        )
    values = [float(v) for v in n_series] + [float(v) for v in d_eff_series]
    if any(not math.isfinite(v) for v in values):
        return False, "window contains a non-finite value (turbulence)"

    deltas = [b - a for a, b in pairwise(values[:TRECENA_DAYS])]
    positive_days = sum(1 for d in deltas if d > 0.0)
    if positive_days < min_positive_days:
        return False, (
            f"only {positive_days} of {TRECENA_DAYS - 1} days improved "
            f"(need >= {min_positive_days} positive)"
        )

    growth = values[TRECENA_DAYS - 1] - values[0]
    if growth < min_net_growth:
        return False, (
            f"net growth {growth:.4f} is below the required {min_net_growth:.2f}"
        )

    mean_d_eff = sum(float(v) for v in d_eff_series) / TRECENA_DAYS
    if mean_d_eff <= min_d_eff:
        return False, f"mean d_eff {mean_d_eff:.3f} must exceed {min_d_eff:.2f}"
    return True, "ok"


class OralArchive:
    """A SQLite archive of fired tablets and the epochs they opened.

    Args:
        path: filesystem path to the database (created if missing).
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.row_factory = sqlite3.Row
        self._migrate()

    # -- lifecycle ------------------------------------------------------
    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def _migrate(self) -> None:
        with self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                "version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at) "
                "VALUES (?, datetime('now'))",
                (SCHEMA_VERSION,),
            )
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS tablets ("
                "tablet_hash TEXT PRIMARY KEY, fired_day INTEGER NOT NULL, "
                "origin_biome TEXT NOT NULL, payload TEXT NOT NULL)"
            )
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS epochs ("
                "epoch_id INTEGER PRIMARY KEY AUTOINCREMENT, opened_day INTEGER NOT NULL, "
                "title TEXT NOT NULL, verse TEXT NOT NULL, tablet_hash TEXT NOT NULL)"
            )

    # -- tablets ---------------------------------------------------------
    def seal(self, tablet: ClayTablet) -> str:
        """Persist a tablet. Idempotent: the hash is the primary key."""
        payload = json.dumps(asdict(tablet), sort_keys=True, separators=(",", ":"))
        with self._conn:
            cursor = self._conn.execute(
                "INSERT OR IGNORE INTO tablets "
                "(tablet_hash, fired_day, origin_biome, payload) VALUES (?, ?, ?, ?)",
                (tablet.tablet_hash, tablet.fired_day, tablet.origin_biome, payload),
            )
            if cursor.rowcount:
                self._conn.execute(
                    "INSERT INTO epochs (opened_day, title, verse, tablet_hash) "
                    "VALUES (?, ?, ?, ?)",
                    (tablet.fired_day, tablet.epoch_title, tablet.epoch_verse,
                     tablet.tablet_hash),
                )
        return tablet.tablet_hash

    def load(self, tablet_hash: str) -> ClayTablet:
        """Reconstruct a tablet exactly as it was sealed."""
        row = self._conn.execute(
            "SELECT payload FROM tablets WHERE tablet_hash = ?", (tablet_hash,)
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown tablet {tablet_hash!r}")
        return self._from_payload(row["payload"])

    def all_tablets(self) -> list[ClayTablet]:
        """Every sealed tablet, oldest first."""
        rows = self._conn.execute(
            "SELECT payload FROM tablets ORDER BY fired_day, tablet_hash"
        ).fetchall()
        return [self._from_payload(row["payload"]) for row in rows]

    @staticmethod
    def _from_payload(payload: str) -> ClayTablet:
        data: dict[str, Any] = json.loads(payload)
        for key in ("loom_seed", "motif_tones", "preserved_skills", "lineage_names"):
            data[key] = tuple(data[key])
        return ClayTablet(**data)

    # -- inheritance -----------------------------------------------------
    def bootstrap_generation_two(self) -> dict[str, Any]:
        """Return the cultural ROM Generation II starts from.

        Returns:
            A dict with ``preserved_skills``, ``lineage_names``,
            ``epoch_title``, ``epoch_verse`` and ``tablet_hash`` taken from the
            newest epoch; empty values when the archive is empty.
        """
        row = self._conn.execute(
            "SELECT t.payload FROM epochs e JOIN tablets t ON t.tablet_hash = e.tablet_hash "
            "ORDER BY e.opened_day DESC, e.epoch_id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return {
                "preserved_skills": [],
                "lineage_names": [],
                "epoch_title": "",
                "epoch_verse": "",
                "tablet_hash": None,
            }
        tablet = self._from_payload(row["payload"])
        return {
            "preserved_skills": list(tablet.preserved_skills),
            "lineage_names": list(tablet.lineage_names),
            "epoch_title": tablet.epoch_title,
            "epoch_verse": tablet.epoch_verse,
            "tablet_hash": tablet.tablet_hash,
        }


def gate_window(
    n_series: Iterable[float], d_eff_series: Iterable[float]
) -> tuple[bool, str]:
    """Convenience wrapper so callers need not spell out both sequences."""
    return evaluate_trecena(list(n_series), list(d_eff_series))


__all__ = [
    "SCHEMA_VERSION",
    "TRECENA_DAYS",
    "KilnGateError",
    "OralArchive",
    "evaluate_trecena",
    "gate_window",
]
