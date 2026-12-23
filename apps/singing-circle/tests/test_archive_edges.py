"""Archive edge cases: explicit parents, ordering, cycles and empty state."""

from __future__ import annotations

import unittest
import shutil
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import sqlite3
from pathlib import Path
from singing_circle.world.archive_store import ArchiveStore, TabletIntegrityError
from singing_circle.daykeeper.contracts import BiomeSnapshot
from singing_circle.daykeeper.protocol import ClayTablet, fire_clay_tablet

def _tablet(day: int, verse: str) -> ClayTablet:
    snapshot = BiomeSnapshot(
        biome_name="river_clay",
        day_index=day,
        surplus_food=0.42,
        is_wayeb=True,
        tzolkin_label="4 Ahau",
        agent_names=("Ix",),
        novelty_n=0.72,
        velocity_dn=0.0,
        d_eff=2.83,
    )
    return fire_clay_tablet(
        snap=snapshot,
        novelty_n=0.72,
        velocity_dn=0.0,
        d_eff=2.83,
        loom_seed=(1, 2, 3),
        motif_tones=(0, 2, 4),
        covenant_id=None,
        preserved_skills=("a",),
        epoch_title=f"T{day}",
        epoch_verse=verse,
    )

class TestPortedArchiveEdgesPy(unittest.TestCase):
    def test_empty_archive_behaviour(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with ArchiveStore(tmp_path / "a.sqlite") as archive:
            assert archive.count() == 0
            assert archive.latest("r1") is None
            assert archive.latest_hash("r1") is None
            legacy = archive.bootstrap("r1")
        assert legacy["tablet_hash"] is None
        assert legacy["preserved_skills"] == []

    def test_explicit_parent_overrides_the_default(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with ArchiveStore(tmp_path / "a.sqlite") as archive:
            first = _tablet(1, "v1")
            second = _tablet(2, "v2")
            archive.seal(first, room_id="r1")
            archive.seal(second, room_id="r1", parent_hash="custom")
            record = archive.latest("r1")
        assert record is not None and record.parent_hash == "custom"

    def test_records_are_sorted_by_day_across_rooms(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with ArchiveStore(tmp_path / "a.sqlite") as archive:
            archive.seal(_tablet(9, "late"), room_id="b")
            archive.seal(_tablet(2, "early"), room_id="a")
            records = archive.records()
        assert [record.fired_day for record in records] == [2, 9]
        assert [record.room_id for record in records] == ["a", "b"]

    def test_lineage_cycle_is_detected(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        path = tmp_path / "a.sqlite"
        first = _tablet(1, "v1")
        second = _tablet(2, "v2")
        with ArchiveStore(path) as archive:
            archive.seal(first, room_id="r1")
            archive.seal(second, room_id="r1")
        with sqlite3.connect(path) as conn:
            conn.execute(
                "UPDATE oral_archive SET parent_hash = ? WHERE tablet_hash = ?",
                (second.tablet_hash, first.tablet_hash),
            )
        with ArchiveStore(path) as archive, self.assertRaises(TabletIntegrityError):
            archive.lineage(second.tablet_hash)

    def test_two_rooms_keep_separate_latest_tablets(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with ArchiveStore(tmp_path / "a.sqlite") as archive:
            one = _tablet(1, "v1")
            two = _tablet(2, "v2")
            archive.seal(one, room_id="a")
            archive.seal(two, room_id="b")
            assert archive.latest_hash("a") == one.tablet_hash
            assert archive.latest_hash("b") == two.tablet_hash
            assert archive.bootstrap("a")["tablet_hash"] == one.tablet_hash


if __name__ == "__main__":
    unittest.main()
