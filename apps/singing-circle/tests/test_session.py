"""The live room session: GL-HONEST-06, glyph mutations, controller, tablet."""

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
from singing_circle._engine.tribe import TrustGraph, load_balance_config
from singing_circle._engine.tribe.lattice import Biome, LatticeState
from singing_circle._engine.tribe.world import AGENTS, WorldRunner

BALANCE = load_balance_config()

PHASES = (0, 2, 4, 6, 8, 10)

STONES = (0, 2, 4, 1, 3, 0)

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
    seats: tuple[SeatView, ...] | None = None,
    start_day: int = 348,
    world: WorldRunner | None = None,
    archive: ArchiveStore | None = None,
) -> RoomSession:
    seats = seats or _views()
    store = archive or ArchiveStore(path / "archive.sqlite")
    config = ServerConfig(
        seed=11,
        start_day=start_day,
        manual_clock=True,
        archive_path=path / "archive.sqlite",
    )
    return RoomSession(
        "r1",
        lambda: seats,
        config=config,
        balance=BALANCE,
        archive=store,
        world=world,
    )

def _play_day(session: RoomSession) -> list[object]:
    outcomes: list[object] = []
    for beat in range(16):
        if beat in PHASES:
            index = PHASES.index(beat)
            session.ingest_note(index % 3, STONES[index])
        outcomes.extend(session.advance_beats(1))
    return outcomes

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

def _arc(session: RoomSession) -> list[object]:
    outcomes: list[object] = []
    for day in range(13):
        if day == 0:
            session.submit_glyph(1, "warn_drought", "brine_flats", TONES, None)
        session.submit_glyph(0, "offer_feast", "brine_flats", TONES, None)
        outcomes.extend(_play_day(session))
    return outcomes

class TestPortedSessionPy(unittest.TestCase):
    def test_boot_state_offers_the_two_legal_rituals(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        state = session.state()
        legal = state["seats"][0]["legal"]
        assert "offer_feast" in legal and "warn_drought" in legal
        assert "propose_covenant" not in legal and "gift_tablet" not in legal
        assert state["wayeb"] is False
        json.dumps(state)

    def test_offer_feast_is_accepted_and_drives_the_next_day(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        decision = session.submit_glyph(0, "offer_feast", "brine_flats", TONES, None)
        assert decision.accepted and decision.effects == ("feast",)
        outcomes = _play_day(session)
        assert outcomes[-1].events
        assert any(event["kind"] == "feast" for event in outcomes[-1].events)
        assert outcomes[-1].state["events"]

    def test_gl_honest_06_refuses_a_hungry_feast(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        world = WorldRunner.boot(11)
        world.lattice = LatticeState(
            biomes=(
                Biome("brine_flats", 0.68, 0.24),
                Biome("oak_ridge", 0.72, 0.26),
                Biome("river_clay", 0.78, 0.10),
            )
        )
        session = _session(tmp_path, world=world)
        decision = session.submit_glyph(0, "offer_feast", "brine_flats", TONES, None)
        assert not decision.accepted
        assert decision.code == "honesty"
        assert "0.15" in decision.reason

    def test_covenant_outside_wayeb_is_refused_by_tier_zero(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path, start_day=0)
        decision = session.submit_glyph(0, "propose_covenant", "brine_flats", TONES, None)
        assert not decision.accepted
        assert decision.code == "honesty"
        assert "Wayeb" in decision.reason

    def test_covenant_inside_wayeb_is_accepted_and_rewrites_the_registry(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        world = WorldRunner.boot(11)
        world.day_index = 359
        session = _session(tmp_path, world=world)
        session.advance_beats(16)  # step one day so the clash friction exists
        assert session.is_wayeb() is True
        decision = session.submit_glyph(0, "seal_covenant", "brine_flats", TONES, None)
        assert decision.accepted and decision.intent == "propose_covenant"
        session.advance_beats(16)
        assert session.world.registry.synthesized
        assert session.world.memes.clash_phi() < 0.05

    def test_gift_without_a_tablet_is_refused(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        decision = session.submit_glyph(0, "gift_tablet", "brine_flats", TONES, None)
        assert not decision.accepted
        assert decision.code == "honesty"
        assert "tablet" in decision.reason

    def test_gift_with_a_sealed_tablet_is_accepted(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        archive = ArchiveStore(tmp_path / "archive.sqlite")
        tablet = _tablet()
        archive.seal(tablet, room_id="r1")
        session = _session(tmp_path, archive=archive)
        assert "gift_tablet" in session.legal_glyphs(0)
        decision = session.submit_glyph(
            0, "gift_tablet", "brine_flats", TONES, tablet.tablet_hash
        )
        assert decision.accepted and decision.effects == ("gift",)

    def test_warn_drought_is_broadcast_and_lifts_trust_one_way(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        decision = session.submit_glyph(0, "warn_drought", "brine_flats", TONES, None)
        assert decision.accepted and decision.effects == ("warning",)
        outcome = session.advance_beats(16)[0]
        assert outcome.state["warnings"] == ["brine_flats"]
        assert session.circle.get("seat_1", "seat_0") == approx(0.52)

    def test_request_bridge_lifts_the_weakest_world_cut(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        world = WorldRunner.boot(11)
        world.trust = TrustGraph.uniform(AGENTS, 0.2)
        session = _session(tmp_path, world=world)
        decision = session.submit_glyph(0, "request_bridge", "brine_flats", TONES, None)
        assert decision.accepted and decision.effects == ("bridge",)
        outcome = session.advance_beats(16)[0]
        bridge_events = [event for event in outcome.events if event["kind"] == "bridge"]
        assert bridge_events and bridge_events[0]["detail"]["weight"] > 0.29
        names = session.world.trust.names
        assert max(
            session.world.trust.matrix[i][j]
            for i in range(len(names))
            for j in range(len(names))
            if i != j
        ) > 0.25

    def test_call_mirror_symmetrises_the_schism(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        world = WorldRunner.boot(11)
        names = world.trust.names
        matrix = [list(row) for row in world.trust.matrix]
        matrix[0][1], matrix[1][0] = 0.72, 0.30
        world.trust = TrustGraph(names, tuple(tuple(row) for row in matrix))
        session = _session(tmp_path, world=world)
        decision = session.submit_glyph(0, "call_mirror", "brine_flats", TONES, None)
        assert decision.accepted and decision.effects == ("mirror",)
        outcome = session.advance_beats(16)[0]
        assert any(event["kind"] == "mirror" for event in outcome.events)
        assert session.world.trust.schism_depth() == approx(0.0)

    def test_dominance_emits_a_damping_hint_and_friction(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path, seats=_views(2))
        for _ in range(8):
            session.ingest_note(0, 0)
            session.advance_beats(1)
        session.ingest_note(1, 2)
        outcomes = session.advance_beats(16 - 8)
        assert outcomes[-1].metrics.damping is not None
        assert any(event["kind"] == "damping" for event in outcomes[-1].events)

    def test_fracture_cancels_healing_and_adds_friction(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path, seats=_views(2))
        session.ingest_note(0, 0)
        session.ingest_note(1, 2)
        outcome = session.advance_beats(16)[0]
        assert outcome.metrics.fracture is True
        assert session.circle.get("seat_0", "seat_1") == approx(0.48)
        assert session.circle.get("seat_1", "seat_0") == approx(0.48)

    def test_tick_counting_and_guards(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        assert session.advance_beats(0) == ()
        with self.assertRaises(ValueError):
            session.advance_beats(-1)
        assert len(session.advance_beats(16)) == 1
        assert len(session.advance_beats(32)) == 2

    def test_phase_hint_is_snapped_to_the_server_beat(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        accepted = session.ingest_note(0, 2, phase=0)
        assert accepted.ok and accepted.beat_phase == 0 and not accepted.snapped
        snapped = session.ingest_note(1, 2, phase=9)
        assert snapped.ok and snapped.snapped and snapped.beat_phase == 0

    def test_bloom_is_the_ema_of_the_window_potency(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        _play_day(session)
        state = session.state()
        potency = session._potency(session.last_metrics)
        assert state["circle"]["bloom"] == approx(0.30 * potency, abs=1e-6)
        assert state["circle"]["d_eff"] > 2.4
        assert state["alpha"]["regime"] in {"habit", "metastable", "optimal", "turbulence"}

    def test_thirteen_day_arc_fires_a_verified_trecena_tablet(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        outcomes = _arc(session)
        fired = [outcome for outcome in outcomes if outcome.tablet is not None]
        assert len(fired) == 1
        tablet = fired[0].tablet
        assert tablet is not None
        assert tablet.fired_day == 361
        assert fired[0].gate == "ok"
        assert fired[0].tablet_event is not None
        assert fired[0].tablet_event["fold"] >= 8
        assert fired[0].tablet_event["verified"] is True
        assert session.archive.count("r1") == 1
        assert session.archive.load(tablet.tablet_hash) == tablet
        assert fired[0].state["archive"]["latest"] == tablet.tablet_hash
        assert "trecena_singing" in tablet.preserved_skills

    def test_only_one_tablet_per_wayeb_window(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        _arc(session)
        for _ in range(3):
            _play_day(session)
        assert session.archive.count("r1") == 1

    def test_bridge_and_mirror_are_unavailable_on_a_healthy_graph(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        bridge = session.submit_glyph(0, "request_bridge", "brine_flats", TONES, None)
        mirror = session.submit_glyph(0, "call_mirror", "brine_flats", TONES, None)
        assert bridge.code == "unavailable"
        assert mirror.code == "unavailable"

    def test_warn_target_must_be_in_distress(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        world = WorldRunner.boot(11)
        world.lattice = LatticeState(
            biomes=(
                Biome("brine_flats", 0.68, 0.24),
                Biome("oak_ridge", 0.72, 0.90),
                Biome("river_clay", 0.78, 0.30),
            )
        )
        session = _session(tmp_path, world=world)
        decision = session.submit_glyph(0, "warn_drought", "oak_ridge", TONES, None)
        assert decision.code == "unavailable"
        assert "not in distress" in decision.reason

    def test_gift_with_an_unknown_hash_is_unavailable(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        archive = ArchiveStore(tmp_path / "archive.sqlite")
        archive.seal(_tablet(), room_id="r1")
        session = _session(tmp_path, archive=archive)
        decision = session.submit_glyph(0, "gift_tablet", "brine_flats", TONES, "deadbeef")
        assert decision.code == "unavailable"
        assert "unknown sealed tablet" in decision.reason

    def test_a_silent_window_still_advances_the_day(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        outcome = session.advance_beats(16)[0]
        assert outcome.metrics.notes == 0
        assert outcome.state["day"] == 349
        assert outcome.state["circle"]["bloom"] == 0.0
        assert outcome.state["alpha"]["regime"] == "habit"

    def test_pending_effects_are_consumed_once(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        session.submit_glyph(0, "offer_feast", "brine_flats", TONES, None)
        first = session.advance_beats(16)[0]
        second = session.advance_beats(16)[0]
        assert any(event["kind"] == "feast" for event in first.events)
        assert not any(event["kind"] == "feast" for event in second.events)

    def test_history_is_capped_at_the_trecena_length(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        for _ in range(16):
            session.advance_beats(16)
        assert len(session.history) == 13

    def test_legacy_tablet_seeds_the_next_generation(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        archive = ArchiveStore(tmp_path / "archive.sqlite")
        legacy = _tablet(day=100)
        archive.seal(legacy, room_id="r1")
        session = _session(tmp_path, archive=archive)
        assert session.latest_hash == legacy.tablet_hash
        outcomes = _arc(session)
        fired = next(
            outcome for outcome in outcomes if outcome.tablet is not None
        )
        assert fired.tablet is not None
        assert fired.tablet.tablet_hash != legacy.tablet_hash
        assert "clay_firing" in fired.tablet.preserved_skills
        record = archive.latest("r1")
        assert record is not None and record.parent_hash == legacy.tablet_hash

    def test_covenant_is_unavailable_after_synthesis(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        world = WorldRunner.boot(11)
        world.day_index = 359
        session = _session(tmp_path, world=world)
        session.advance_beats(16)
        assert session.submit_glyph(0, "propose_covenant", None, TONES, None).accepted
        session.advance_beats(16)
        again = session.submit_glyph(0, "propose_covenant", None, TONES, None)
        assert again.code == "unavailable"

    def test_disconnected_seat_notes_are_refused(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        seats = tuple(
            SeatView(view.index, view.name, view.biome, view.role, view.index < 2)
            for view in _views()
        )
        session = _session(tmp_path, seats=seats)
        assert session.ingest_note(2, 0).code == "not_joined"

    def test_the_arc_passes_through_habit_then_optimal(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        outcomes = _arc(session)
        regimes = [outcome.state["alpha"]["regime"] for outcome in outcomes]
        assert regimes[0] == "habit"
        assert "optimal" in regimes

    def test_state_after_the_arc_is_json_serializable(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        _arc(session)
        state = session.state()
        assert json.loads(json.dumps(state)) == state
        assert state["archive"]["tablets"] == 1
        assert state["trecena"]["days"] == 13

    def test_two_identical_sessions_replay_the_same_tablet(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        left = _session(tmp_path / "left")
        right = _session(tmp_path / "right")
        left_outcomes = _arc(left)
        right_outcomes = _arc(right)
        assert left.latest_hash == right.latest_hash
        assert json.dumps(left_outcomes[-1].state, sort_keys=True) == json.dumps(
            right_outcomes[-1].state, sort_keys=True
        )

    def test_note_flood_and_glyph_limits(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        for _ in range(8):
            assert session.ingest_note(0, 0).ok
        assert session.ingest_note(0, 0).code == "note_flood"
        assert session.submit_glyph(0, "offer_feast", "brine_flats", TONES, None).accepted
        second = session.submit_glyph(0, "offer_feast", "brine_flats", TONES, None)
        assert not second.accepted and second.code == "glyph_limit"
        assert session.legal_glyphs(0) == ()

    def test_not_joined_and_unknown_sentinels(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        decision = session.submit_glyph(6, "offer_feast", None, TONES, None)
        assert decision.code == "not_joined"
        assert session.ingest_note(6, 0).code == "not_joined"
        assert session.submit_glyph(0, "shout", None, TONES, None).code == "symbol"


if __name__ == "__main__":
    unittest.main()
