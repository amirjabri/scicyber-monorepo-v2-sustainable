"""The asymmetric trust graph: erosion, hoarding resentment, feast healing."""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import dataclasses
from singing_circle._engine.tribe.config import load_balance_config
from singing_circle._engine.tribe.trust_graph import TrustGraph, advance

NAMES = ("a", "b", "c")

def _graph(value: float = 0.5) -> TrustGraph:
    return TrustGraph.uniform(NAMES, value)

class TestPortedTrustGraphPy(unittest.TestCase):
    def test_uniform_graph_is_symmetric_and_clamped(self) -> None:
        graph = _graph(0.5)
        assert graph.get("a", "b") == 0.5
        assert graph.get("b", "a") == 0.5
        assert all(0.0 <= v <= 1.0 for row in graph.matrix for v in row)

    def test_ego_drift_erodes_trust(self) -> None:
        cfg = load_balance_config()
        graph = TrustGraph.uniform(NAMES, 0.5)
        after = advance(graph, config=cfg)
        rate = cfg.social.ego_drift_rate
        assert after.get("a", "b") == approx(0.5 * (1 - rate), abs=1e-12)
        assert after.get("b", "a") == approx(0.5 * (1 - rate), abs=1e-12)

    def test_erosion_is_proportional_to_trust(self) -> None:
        cfg = load_balance_config()
        low = TrustGraph.uniform(NAMES, 0.01)
        high = TrustGraph.uniform(NAMES, 0.99)
        after_low = advance(low, config=cfg).get("a", "b")
        after_high = advance(high, config=cfg).get("a", "b")
        loss_low = 0.01 - after_low
        loss_high = 0.99 - after_high
        assert loss_high > loss_low * 50  # absolute loss tracks the level
        assert loss_low > 0.0 and loss_high > 0.0

    def test_hoarding_penalty_lands_on_the_incoming_edge(self) -> None:
        cfg = load_balance_config()
        graph = _graph(0.5)
        after = advance(graph, config=cfg, hoard_ratios={"a": 0.9, "b": 0.0, "c": 0.0})
        # `a` hoards, so its neighbours resent *a*: the edge into `a` falls.
        assert after.get("b", "a") < after.get("a", "b")
        assert after.get("c", "a") < after.get("a", "c")
        assert after.schism_depth() > 0.0

    def test_schism_depth_grows_on_a_hoard_day(self) -> None:
        cfg = load_balance_config()
        graph = _graph(0.5)
        after = advance(graph, config=cfg, hoard_ratios={"a": 0.9, "b": 0.0, "c": 0.0})
        assert after.schism_depth() > graph.schism_depth()

    def test_feast_heals_both_directions(self) -> None:
        cfg = load_balance_config()
        graph = TrustGraph.uniform(NAMES, 0.4)
        after = advance(graph, config=cfg, feast=True)
        gain = cfg.social.feast_trust_gain
        # Erosion runs first, then the feast adds symmetrically.
        expected = 0.4 * (1 - cfg.social.ego_drift_rate) + gain
        assert after.get("a", "b") == approx(expected, abs=1e-12)
        assert after.get("b", "a") == approx(expected, abs=1e-12)

    def test_weakest_cut_breaks_ties_by_sorted_names(self) -> None:
        graph = _graph(0.5)
        first = graph.weakest_cut()
        assert first[0] == "a" and first[1] == "b"
        # Reversing the insertion order must not change the answer.
        reversed_graph = TrustGraph.uniform(tuple(reversed(NAMES)), 0.5)
        assert reversed_graph.weakest_cut() == first

    def test_weakest_cut_targets_the_lowest_edge(self) -> None:
        graph = TrustGraph.uniform(NAMES, 0.6)
        weakened = graph.with_edge("b", "c", 0.2)
        a, b, weight = weakened.weakest_cut()
        assert (a, b) == ("b", "c")
        assert weight == approx(0.2)

    def test_connected_graph_has_positive_lambda2(self) -> None:
        graph = _graph(0.5)
        assert graph.lam2() > 0.0

    def test_disconnected_graph_has_zero_lambda2_without_nan(self) -> None:
        graph = TrustGraph.uniform(NAMES, 0.0)
        assert graph.lam2() == 0.0
        graph2 = graph.with_edge("a", "b", 0.5)
        assert graph2.lam2() == 0.0  # `c` is isolated -> disconnects the spectrum

    def test_cut_below_reports_the_parochial_edges(self) -> None:
        graph = _graph(0.6).with_edge("b", "c", 0.2)
        edges = graph.cut_below(0.35)
        assert ("b", "c", approx(0.2)) in [(a, b, w) for a, b, w in edges]
        assert all(w < 0.35 for _a, _b, w in edges)

    def test_graph_is_frozen(self) -> None:
        graph = _graph()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            graph.names = ("z",)  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
