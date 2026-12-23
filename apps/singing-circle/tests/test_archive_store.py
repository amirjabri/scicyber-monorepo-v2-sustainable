"""The hub's SQLite oral archive: round-trips, lineage and tamper detection."""

from __future__ import annotations

import unittest
import shutil
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import json
import sqlite3
from pathlib import Path
from singing_circle.world.archive_store import ArchiveStore, TabletIntegrityError
from singing_circle.daykeeper.contracts import BiomeSnapshot
from singing_circle.daykeeper.protocol import ClayTablet, fire_clay_tablet

CREATED = "2026-12-12T00:00:00+00:00"

def _tablet(day: int = 137, verse: str = "v1") -> ClayTablet:
    snapshot = BiomeSnapshot(
        biome_name="river_clay",
        day_index=day,
        surplus_food=0.42,
        is_wayeb=True,
        tzolkin_label="4 Ahau",
        agent_names=("Ix", "Kal", "Nim"),
        novelty_n=0.72,
        velocity_dn=0.021,
        d_eff=2.83,
    )
    return fire_clay_tablet(
        snap=snapshot,
        novelty_n=0.72,
        velocity_dn=0.021,
        d_eff=2.83,
        loom_seed=(7, 11, 13),
        motif_tones=(0, 2, 4),
        covenant_id="sacred_commons_larder",
        preserved_skills=("clay_firing", "weir_building"),
        epoch_title=f"Epoch {day}",
        epoch_verse=verse,
    )

def _store(path: Path) -> ArchiveStore:
    return ArchiveStore(path, clock_fn=lambda: CREATED)

class TestPortedArchiveStorePy(unittest.TestCase):
    def test_round_trip_is_byte_identical(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        tablet = _tablet()
        with _store(tmp_path / "a.sqlite") as archive:
            archive.seal(tablet, room_id="r1")
            restored = archive.load(tablet.tablet_hash)
        assert restored == tablet

    def test_seal_is_idempotent_and_records_metadata(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        tablet = _tablet()
        with _store(tmp_path / "a.sqlite") as archive:
            archive.seal(tablet, room_id="r1")
            archive.seal(tablet, room_id="r1")
            records = archive.records("r1")
        assert len(records) == 1
        record = records[0]
        assert record.created_at == CREATED
        assert record.verified is True
        assert len(record.payload_sha256) == 64

    def test_parent_lineage_walks_root_first(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        first, second, third = _tablet(day=1), _tablet(day=2, verse="v2"), _tablet(day=3, verse="v3")
        with _store(tmp_path / "a.sqlite") as archive:
            archive.seal(first, room_id="r1", parent_hash=None)
            archive.seal(second, room_id="r1")
            archive.seal(third, room_id="r1")
            chain = archive.lineage(third.tablet_hash)
        assert [record.tablet_hash for record in chain] == [
            first.tablet_hash,
            second.tablet_hash,
            third.tablet_hash,
        ]
        assert chain[1].parent_hash == first.tablet_hash

    def test_rooms_are_isolated(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with _store(tmp_path / "a.sqlite") as archive:
            archive.seal(_tablet(day=1), room_id="a")
            archive.seal(_tablet(day=2), room_id="b")
            assert archive.count() == 2
            assert [record.room_id for record in archive.records("a")] == ["a"]
            assert archive.latest("a") is not None

    def test_unknown_tablet_raises_key_error(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with _store(tmp_path / "a.sqlite") as archive:
            with self.assertRaises(KeyError):
                archive.load("deadbeef")
            with self.assertRaises(KeyError):
                archive.lineage("deadbeef")

    def test_tampered_payload_is_detected(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        path = tmp_path / "a.sqlite"
        tablet = _tablet()
        with _store(path) as archive:
            archive.seal(tablet, room_id="r1")
        with sqlite3.connect(path) as conn:
            row = conn.execute(
                "SELECT payload FROM oral_archive WHERE tablet_hash = ?",
                (tablet.tablet_hash,),
            ).fetchone()
            tampered = row[0].replace('"v1"', '"v9"')
            conn.execute(
                "UPDATE oral_archive SET payload = ? WHERE tablet_hash = ?",
                (tampered, tablet.tablet_hash),
            )
        with _store(path) as archive:
            with self.assertRaises(TabletIntegrityError):
                archive.load(tablet.tablet_hash)
            assert archive.records("r1")[0].verified is False

    def test_invalid_tablet_is_refused(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        tablet = _tablet()
        broken = ClayTablet(**{**tablet.__dict__, "epoch_verse": "changed"})
        with _store(tmp_path / "a.sqlite") as archive, self.assertRaises(TabletIntegrityError):
            archive.seal(broken, room_id="r1")

    def test_bootstrap_inherits_the_newest_tablet(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        tablet = _tablet()
        with _store(tmp_path / "a.sqlite") as archive:
            archive.seal(tablet, room_id="r1")
            legacy = archive.bootstrap("r1")
        assert legacy["preserved_skills"] == list(tablet.preserved_skills)
        assert legacy["lineage_names"] == list(tablet.lineage_names)
        assert legacy["epoch_title"] == tablet.epoch_title
        assert legacy["tablet_hash"] == tablet.tablet_hash

    def test_schema_migrations_records_version_one(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        path = tmp_path / "a.sqlite"
        with _store(path):
            pass
        with sqlite3.connect(path) as conn:
            rows = conn.execute(
                "SELECT version FROM schema_migrations ORDER BY version"
            ).fetchall()
        assert [row[0] for row in rows] == [1]

    def test_records_are_canonical_payloads(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        tablet = _tablet()
        with _store(tmp_path / "a.sqlite") as archive:
            archive.seal(tablet, room_id="r1")
        with sqlite3.connect(tmp_path / "a.sqlite") as conn:
            payload = conn.execute("SELECT payload FROM oral_archive").fetchone()[0]
        assert json.loads(payload)["tablet_hash"] == tablet.tablet_hash
        assert payload == json.dumps(
            tablet.__dict__, sort_keys=True, separators=(",", ":")
        )


if __name__ == "__main__":
    unittest.main()
