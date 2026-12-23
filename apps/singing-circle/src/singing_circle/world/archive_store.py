"""The hub's SQLite oral archive: room-scoped, lineage-linked clay tablets.

The sealed :class:`~glyphlang.protocol.ClayTablet` payload is stored verbatim as
canonical JSON, exactly as fired. Metadata (room, parent lineage hash, timestamp,
full payload SHA-256) lives beside it, so the artefact's own hash is never
polluted by transport bookkeeping.

This store is deliberately separate from Tier 2's frozen M1 ``OralArchive``:
M1's schema and tests stay untouched while the live hub adds room lineage.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

from singing_circle.daykeeper.protocol import ClayTablet, verify_and_render_tablet

SCHEMA_VERSION = 1


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class TabletIntegrityError(ValueError):
    """A stored tablet no longer matches its sealed digest."""


@dataclass(frozen=True)
class TabletRecord:
    """One archived tablet plus the metadata the hub needs to rebuild lineage."""

    tablet_hash: str
    payload_sha256: str
    room_id: str
    fired_day: int
    origin_biome: str
    parent_hash: str | None
    epoch_title: str
    epoch_verse: str
    created_at: str
    verified: bool


def _canonical(tablet: ClayTablet) -> str:
    return json.dumps(asdict(tablet), sort_keys=True, separators=(",", ":"))


def _tablet_from_payload(payload: str) -> ClayTablet:
    data: dict[str, Any] = json.loads(payload)
    for key in ("loom_seed", "motif_tones", "preserved_skills", "lineage_names"):
        data[key] = tuple(data[key])
    return ClayTablet(**data)


class ArchiveStore:
    """A SQLite archive of fired tablets, scoped by room and parent lineage."""

    def __init__(
        self,
        path: str | Path,
        *,
        clock_fn: Callable[[], str] | None = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._clock: Callable[[], str] = clock_fn or _utc_now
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
                "VALUES (?, ?)",
                (SCHEMA_VERSION, self._clock()),
            )
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS oral_archive ("
                "tablet_hash TEXT PRIMARY KEY, payload_sha256 TEXT NOT NULL, "
                "room_id TEXT NOT NULL, fired_day INTEGER NOT NULL, "
                "origin_biome TEXT NOT NULL, parent_hash TEXT, "
                "payload TEXT NOT NULL, created_at TEXT NOT NULL, "
                "verified INTEGER NOT NULL)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS oral_archive_room_day "
                "ON oral_archive (room_id, fired_day)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS oral_archive_parent "
                "ON oral_archive (parent_hash)"
            )

    # -- tablets --------------------------------------------------------
    def seal(
        self,
        tablet: ClayTablet,
        *,
        room_id: str,
        parent_hash: str | None = None,
        created_at: str | None = None,
    ) -> str:
        """Persist a sealed tablet. Idempotent on the tablet hash.

        Args:
            tablet: the artefact to archive.
            room_id: the room whose lineage receives it.
            parent_hash: lineage link; defaults to the room's newest tablet.
            created_at: timestamp override (tests inject a fixed value).

        Returns:
            The sealed ``tablet_hash``.

        Raises:
            TabletIntegrityError: if the tablet does not verify or the stored
                payload for an existing hash differs.
        """
        payload = _canonical(tablet)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        if not verify_and_render_tablet(tablet)[0]:
            raise TabletIntegrityError("tablet does not verify")
        parent = self.latest_hash(room_id) if parent_hash is None else parent_hash
        row = self._conn.execute(
            "SELECT payload FROM oral_archive WHERE tablet_hash = ?",
            (tablet.tablet_hash,),
        ).fetchone()
        if row is not None:
            if row["payload"] != payload:
                raise TabletIntegrityError(
                    f"hash collision for {tablet.tablet_hash!r}: payload differs"
                )
            return tablet.tablet_hash
        with self._conn:
            self._conn.execute(
                "INSERT INTO oral_archive (tablet_hash, payload_sha256, room_id, "
                "fired_day, origin_biome, parent_hash, payload, created_at, verified) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    tablet.tablet_hash,
                    digest,
                    room_id,
                    tablet.fired_day,
                    tablet.origin_biome,
                    parent,
                    payload,
                    created_at or self._clock(),
                    1,
                ),
            )
        return tablet.tablet_hash

    def load(self, tablet_hash: str) -> ClayTablet:
        """Reconstruct and verify a tablet exactly as it was sealed."""
        row = self._conn.execute(
            "SELECT payload FROM oral_archive WHERE tablet_hash = ?", (tablet_hash,)
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown tablet {tablet_hash!r}")
        tablet = _tablet_from_payload(row["payload"])
        if not verify_and_render_tablet(tablet)[0]:
            raise TabletIntegrityError(f"tablet {tablet_hash!r} failed verification")
        return tablet

    # -- reads ----------------------------------------------------------
    def records(self, room_id: str | None = None) -> list[TabletRecord]:
        """Every archived tablet, oldest day first, optionally per room."""
        if room_id is None:
            rows = self._conn.execute(
                "SELECT * FROM oral_archive ORDER BY fired_day, rowid"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM oral_archive WHERE room_id = ? ORDER BY fired_day, rowid",
                (room_id,),
            ).fetchall()
        return [self._record(row) for row in rows]

    def latest(self, room_id: str) -> TabletRecord | None:
        """The newest tablet archived for ``room_id``."""
        row = self._conn.execute(
            "SELECT * FROM oral_archive WHERE room_id = ? "
            "ORDER BY fired_day DESC, rowid DESC LIMIT 1",
            (room_id,),
        ).fetchone()
        return None if row is None else self._record(row)

    def latest_hash(self, room_id: str) -> str | None:
        """The parent hash a new tablet in ``room_id`` should carry."""
        record = self.latest(room_id)
        return None if record is None else record.tablet_hash

    def lineage(self, tablet_hash: str) -> list[TabletRecord]:
        """Walk parent links from the root to ``tablet_hash`` (cycle-guarded)."""
        chain: list[TabletRecord] = []
        seen: set[str] = set()
        current: str | None = tablet_hash
        while current is not None:
            if current in seen:
                raise TabletIntegrityError(f"lineage cycle at {current!r}")
            seen.add(current)
            row = self._conn.execute(
                "SELECT * FROM oral_archive WHERE tablet_hash = ?", (current,)
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown tablet {current!r}")
            record = self._record(row)
            chain.append(record)
            current = record.parent_hash
            if len(chain) > 4096:
                raise TabletIntegrityError("lineage exceeds the depth guard")
        chain.reverse()
        return chain

    def bootstrap(self, room_id: str) -> dict[str, Any]:
        """Return the cultural ROM a new session inherits from this room."""
        record = self.latest(room_id)
        if record is None:
            return {
                "preserved_skills": [],
                "lineage_names": [],
                "epoch_title": "",
                "epoch_verse": "",
                "tablet_hash": None,
            }
        tablet = self.load(record.tablet_hash)
        return {
            "preserved_skills": list(tablet.preserved_skills),
            "lineage_names": list(tablet.lineage_names),
            "epoch_title": tablet.epoch_title,
            "epoch_verse": tablet.epoch_verse,
            "tablet_hash": tablet.tablet_hash,
        }

    def count(self, room_id: str | None = None) -> int:
        """Number of archived tablets (optionally per room)."""
        if room_id is None:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM oral_archive").fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM oral_archive WHERE room_id = ?", (room_id,)
            ).fetchone()
        return int(row["n"]) if row is not None else 0

    @staticmethod
    def _record(row: sqlite3.Row) -> TabletRecord:
        tablet: ClayTablet | None = None
        try:
            tablet = _tablet_from_payload(row["payload"])
            verified = bool(verify_and_render_tablet(tablet)[0])
        except (ValueError, TypeError):
            verified = False
        return TabletRecord(
            tablet_hash=str(row["tablet_hash"]),
            payload_sha256=str(row["payload_sha256"]),
            room_id=str(row["room_id"]),
            fired_day=int(row["fired_day"]),
            origin_biome=str(row["origin_biome"]),
            parent_hash=None if row["parent_hash"] is None else str(row["parent_hash"]),
            epoch_title=str(tablet.epoch_title) if tablet is not None and verified else "",
            epoch_verse=str(tablet.epoch_verse) if tablet is not None and verified else "",
            created_at=str(row["created_at"]),
            verified=verified,
        )


__all__ = [
    "SCHEMA_VERSION",
    "ArchiveStore",
    "TabletIntegrityError",
    "TabletRecord",
]

