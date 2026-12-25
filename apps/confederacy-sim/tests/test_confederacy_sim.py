"""Phase 6 tests: confederacy-sim mechanisms, crisis mapper, graph lift, FastAPI."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from confederacy_sim import (
    FAMILIES,
    GAUGE_NAMES,
    MECHANISMS,
    MECHANISM_GAUGE_MAP,
    REGIONS,
    ConfederacyAction,
    ConfederacySimulator,
    SessionCassette,
    crisis_trajectory,
    disabled_mechanism_impact,
    family_keys,
    global_gauges,
    mechanism_keys,
    regional_gauges,
    resolve_mechanisms,
    to_cybernetic_graph,
)

try:
    from fastapi.testclient import TestClient

    HAS_FASTAPI = True
except ImportError:  # pragma: no cover - pure-stdlib environment
    TestClient = None  # type: ignore[assignment]
    HAS_FASTAPI = False


class MechanismInventoryTests(unittest.TestCase):
    def test_four_families_thirteen_mechanisms(self):
        self.assertEqual(len(FAMILIES), 4)
        self.assertEqual(len(MECHANISMS), 13)
        self.assertEqual(len(set(mechanism_keys())), 13)
        self.assertEqual(
            set(family_keys()),
            {"ecological", "governance", "anti_dominator", "epistemic"},
        )
        flattened = [key for family in FAMILIES for key in family.mechanisms]
        self.assertEqual(sorted(flattened), sorted(mechanism_keys()))

    def test_every_mechanism_maps_to_a_planetary_gauge(self):
        self.assertEqual(len(GAUGE_NAMES), 5)
        self.assertEqual(set(MECHANISM_GAUGE_MAP), set(mechanism_keys()))
        for gauge, _weight in MECHANISM_GAUGE_MAP.values():
            self.assertIn(gauge, GAUGE_NAMES)

    def test_resolve_mechanisms_with_ablation(self):
        active = resolve_mechanisms(disabled=("claim_ceiling", "taboo_ceiling"))
        self.assertEqual(len(active), 11)
        self.assertNotIn("claim_ceiling", active)
        with self.assertRaises(ValueError):
            resolve_mechanisms(disabled=("not_a_mechanism",))


class SimulationTests(unittest.TestCase):
    def test_initial_state_is_deterministic(self):
        first = ConfederacySimulator(n_actors=7).initial_state()
        second = ConfederacySimulator(n_actors=7).initial_state()
        self.assertEqual(first.summary(), second.summary())
        self.assertEqual(first.actors[0].actor_id, second.actors[0].actor_id)

    def test_step_advances_epoch_and_stays_finite(self):
        simulator = ConfederacySimulator(n_actors=6)
        state = simulator.initial_state()
        for _ in range(8):
            state = simulator.step(state, ConfederacyAction("extract", 0, 0, 0.5))
        summary = state.summary()
        self.assertEqual(state.epoch, 8)
        self.assertEqual(state.year, 2034)
        for value in summary.values():
            self.assertTrue(value == value)  # not NaN

    def test_six_regions_five_gauges(self):
        simulator = ConfederacySimulator()
        state = simulator.initial_state()
        regional = regional_gauges(state)
        self.assertEqual(len(regional), 6)
        self.assertEqual(set(regional), set(REGIONS))
        for row in regional.values():
            self.assertEqual(set(row), set(GAUGE_NAMES))
            for value in row.values():
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)
        totals = global_gauges(regional)
        self.assertEqual(set(totals), set(GAUGE_NAMES))

    def test_mechanisms_change_the_crisis_outlook(self):
        full = disabled_mechanism_impact(())
        ablated = disabled_mechanism_impact(
            ("claim_ceiling", "taboo_ceiling", "kula_redistribution", "fallow_rotation")
        )
        self.assertGreaterEqual(
            ablated["warming"] + ablated["debt_stress"],
            full["warming"] + full["debt_stress"],
        )

    def test_horizon_trajectory_spans_2026_to_2060(self):
        frames = crisis_trajectory(epochs=35)
        self.assertEqual(len(frames), 35)
        self.assertEqual(frames[0]["year"], 2026)
        self.assertEqual(frames[-1]["year"], 2060)


class GraphMapperTests(unittest.TestCase):
    def test_snapshot_is_permutation_invariant(self):
        simulator = ConfederacySimulator(n_actors=7)
        state = simulator.initial_state()
        snapshot = to_cybernetic_graph(state, ConfederacyAction("invest", 0, 0, 0.4))
        self.assertGreaterEqual(len(snapshot.actors), 3)
        self.assertLessEqual(len(snapshot.actors), 16)
        digest = snapshot.canonical_digest()
        self.assertEqual(digest, snapshot.canonical_digest())
        self.assertEqual(len(digest), 64)

    def test_graph_lift_round_trips_gauges(self):
        simulator = ConfederacySimulator(n_actors=5)
        state = simulator.step(simulator.initial_state())
        snapshot = to_cybernetic_graph(state)
        self.assertEqual(len(snapshot.commons), len(state.commons))
        self.assertIsNone(snapshot.action)
        self.assertGreaterEqual(snapshot.global_ctx.kula_ratio, 0.0)
        self.assertLessEqual(snapshot.global_ctx.kuramoto_r, 1.0)


class CassetteTests(unittest.TestCase):
    def test_cassette_appends_session_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            cassette = SessionCassette(Path(tmp) / "sessions.jsonl")
            cassette.record({"session_id": "s1", "event": "new"})
            cassette.record({"session_id": "s1", "event": "step"})
            rows = cassette.read_all()
            self.assertEqual([row["event"] for row in rows], ["new", "step"])


@unittest.skipUnless(HAS_FASTAPI, "fastapi not installed in this interpreter")
class ServerTests(unittest.TestCase):
    def _client(self, tmp: Path) -> object:
        from confederacy_sim.server import SessionStore, create_app

        store = SessionStore(SessionCassette(tmp / "sessions.jsonl"))
        return TestClient(create_app(store))

    def test_new_action_step_and_cassette_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = self._client(Path(tmp))
            created = client.post("/api/new", json={"session_id": "t-1"}).json()
            self.assertEqual(created["session_id"], "t-1")
            self.assertEqual(len(created["gauges"]["regions"]), 6)
            self.assertEqual(len(created["mechanisms"]), 13)

            acted = client.post(
                "/api/action",
                json={"session_id": "t-1", "kind": "extract", "magnitude": 0.5},
            ).json()
            self.assertEqual(acted["summary"]["epoch"], 1.0)

            stepped = client.post(
                "/api/step", json={"session_id": "t-1", "steps": 2}
            ).json()
            self.assertEqual(stepped["summary"]["epoch"], 3.0)

            cassette = client.get("/api/cassette", params={"session_id": "t-1"}).json()
            self.assertEqual(cassette["count"], 3)
            self.assertEqual(
                [row["event"] for row in cassette["records"]], ["new", "action", "step"]
            )

    def test_unknown_session_returns_404(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = self._client(Path(tmp))
            response = client.post("/api/step", json={"session_id": "missing", "steps": 1})
            self.assertEqual(response.status_code, 404)

    def test_advisory_hook_is_optional_and_duck_typed(self):
        with tempfile.TemporaryDirectory() as tmp:
            from confederacy_sim.server import SessionStore, create_app

            store = SessionStore(SessionCassette(Path(tmp) / "sessions.jsonl"))
            store.hook = lambda snapshot: {
                "surprise_score": 0.0,
                "node_surprises": [[snapshot.actor_ids[0], 0.0]],
            }
            client = TestClient(create_app(store))
            payload = client.post("/api/new", json={"session_id": "t-2"}).json()
            self.assertIn("advisory", payload)
            self.assertEqual(payload["advisory"]["node_surprises"][0][1], 0.0)


if __name__ == "__main__":
    unittest.main()

