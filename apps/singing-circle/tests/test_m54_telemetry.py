"""M5.4 meme ecology telemetry and cultural-ROM ancestor state."""

from __future__ import annotations

import unittest
import shutil
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import json
from pathlib import Path
from singing_circle.world.archive_store import ArchiveStore
from singing_circle.world.config import ServerConfig
from singing_circle.world.rooms import SeatView
from singing_circle.world.session import RoomSession
from singing_circle.daykeeper.contracts import BiomeSnapshot
from singing_circle.daykeeper.protocol import ClayTablet, fire_clay_tablet
from singing_circle._engine.tribe import load_balance_config
from singing_circle._engine.tribe.meme_ecology import NORMS
from singing_circle._engine.tribe.world import WorldRunner

BALANCE = load_balance_config()

TONES = (0, 2, 4, 1)

def _views(count: int = 3) -> tuple[SeatView, ...]:
    specs = (
        (0, "Uma", "river_clay", "valley"),
        (1, "Kal", "brine_flats", "valley"),
        (2, "Nim", "oak_ridge", "valley"),
    )
    return tuple(SeatView(i, n, b, r, True) for i, n, b, r in specs[:count])

def _session(
    path: Path,
    *,
    start_day: int = 348,
    world: WorldRunner | None = None,
    archive: ArchiveStore | None = None,
) -> RoomSession:
    store = archive or ArchiveStore(path / "archive.sqlite")
    config = ServerConfig(
        seed=11,
        start_day=start_day,
        manual_clock=True,
        archive_path=path / "archive.sqlite",
    )
    return RoomSession(
        "r1",
        lambda: _views(),
        config=config,
        balance=BALANCE,
        archive=store,
        world=world,
    )

def _tablet(day: int = 137) -> ClayTablet:
    snapshot = BiomeSnapshot(
        biome_name="river_clay",
        day_index=day,
        surplus_food=0.42,
        is_wayeb=True,
        tzolkin_label="4 Ahau",
        agent_names=("Uma", "Kal"),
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
        covenant_id=None,
        preserved_skills=("clay_firing",),
        epoch_title="Old Epoch",
        epoch_verse="v1",
    )

class TestPortedM54TelemetryPy(unittest.TestCase):
    def test_memes_telemetry_shape_and_ranges(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        state = session.state()
        memes = state["memes"]
        assert set(memes) == {"clash", "harmony", "norms", "covenants"}
        assert 0.0 <= memes["clash"] <= 1.0
        assert 0.0 <= memes["harmony"] <= 1.0
        assert len(memes["norms"]) == len(NORMS)
        assert abs(sum(memes["norms"]) - 1.0) <= 1e-3
        assert memes["covenants"] == 0
        json.dumps(state)

    def test_memes_clash_drops_and_harmony_rises_after_a_covenant(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        world = WorldRunner.boot(11)
        world.day_index = 359
        session = _session(tmp_path, world=world)
        session.advance_beats(16)  # one day so the compatibility matrix exists
        before = session.state()["memes"]
        assert before["clash"] > 0.0
        assert before["harmony"] == approx(0.0)
        assert session.submit_glyph(0, "propose_covenant", None, TONES, None).accepted
        session.advance_beats(16)
        after = session.state()["memes"]
        assert after["clash"] < before["clash"]
        assert after["harmony"] > before["harmony"]
        assert after["covenants"] == 1

    def test_ancestor_is_null_on_generation_one(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        assert session.state()["ancestor"] is None

    def test_ancestor_populates_from_archive_on_generation_two(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        archive = ArchiveStore(tmp_path / "archive.sqlite")
        tablet = _tablet()
        archive.seal(tablet, room_id="r1")
        session = _session(tmp_path, archive=archive)
        ancestor = session.state()["ancestor"]
        assert ancestor is not None
        assert ancestor["generation"] == 2
        assert ancestor["digest"] == tablet.tablet_hash
        assert ancestor["motif"] == list(tablet.motif_tones)
        assert len(ancestor["grid"]) == 16
        assert all(len(row) == 16 for row in ancestor["grid"])

    def test_ancestor_refreshes_when_a_newer_tablet_is_sealed(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        assert session.state()["ancestor"] is None
        tablet = _tablet()
        session.archive.seal(tablet, room_id="r1")
        ancestor = session.state()["ancestor"]
        assert ancestor is not None and ancestor["generation"] == 2
        assert ancestor["digest"] == tablet.tablet_hash

    def test_reset_clears_autonomous_and_ancestor_state(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        session.auto_steps = ((2, 2),)
        session.auto_active = True
        session._ancestor_key = (1, "digest")
        session._ancestor_cache = {"generation": 2}
        session.reset()
        assert session.auto_steps == ()
        assert session.auto_active is False
        assert session._ancestor_key is None
        assert session._ancestor_cache is None


if __name__ == "__main__":
    unittest.main()
