import math
import unittest

from glyphlang import AnalogicalGlyph, ClayTablet
from shamanic_engine import (
    MAX_CELL_DEPTH,
    MAX_CELL_GLYPHS,
    MAX_CELL_TABLETS,
    CellBoundaryRecord,
    CellMode,
    CellObservation,
    ConcernAccumulator,
    ConcernLevel,
    RecursionDepthError,
    SwarmCell,
    audit_analogy,
    marginal_variable_map_diversity,
)

VALID_FALSIFIER = (
    "if plaque fails to track bed load in flume trials the whole map is void"
)


def _glyph(
    source: str = "river",
    target: str = "artery",
    pairs: tuple[tuple[str, str], ...] = (("bed_load", "plaque"), ("bank", "wall")),
    suffix: str = "",
) -> AnalogicalGlyph:
    falsifier = VALID_FALSIFIER + (f" ({suffix})" if suffix else "")
    return AnalogicalGlyph(
        source_domain=source,
        target_domain=target,
        shared_invariant="branching flux",
        variable_map=pairs,
        falsifier=falsifier,
    )


def _invalid_glyph() -> AnalogicalGlyph:
    return AnalogicalGlyph(
        source_domain="river",
        target_domain="artery",
        shared_invariant="inv",
        variable_map=(("a", "b"),),
        falsifier="too short",
    )


def _tablet(epoch: int = 1) -> ClayTablet:
    return ClayTablet(
        epoch=epoch,
        prev_tablet_digest="",
        surviving_glyph_digests=(),
        invariant_summary="flux",
        mean_kula_ratio=0.8,
        mean_ftle=0.05,
    )


class TestConcernAccumulator(unittest.TestCase):
    def test_leaky_integrator_formula(self) -> None:
        acc = ConcernAccumulator(lam=0.25)
        self.assertEqual(acc.value, 0.0)
        self.assertIs(acc.level, ConcernLevel.NOMINAL)
        # e = 0.5 * 0.5 = 0.25 -> c = 0.75 * 0 + 0.25 * 0.25 = 0.0625
        step = acc.observe(honest_failures=1, honest_total=2)
        self.assertEqual(step.value, 0.0625)
        self.assertIs(step.level, ConcernLevel.NOMINAL)
        # e = 0.3 * 1.0 = 0.3 -> c = 0.25 * 0.3 = 0.075
        self.assertEqual(
            acc.observe(centrality_spike=1.0).value, 0.075
        )
        # e = 0.2 * normalized_surprise(1.0) = 0.1 -> c = 0.025
        self.assertEqual(acc.observe(surprise_score=1.0).value, 0.025)
        # Fused: 0.5 * 1.0 + 0.3 * 1.0 + 0.2 * 0.5 = 0.9 -> c = 0.225
        fused = acc.observe(
            honest_failures=3,
            honest_total=3,
            centrality_spike=1.0,
            surprise_score=1.0,
        )
        self.assertEqual(fused.value, 0.225)

    def test_levels_follow_thresholds_and_saturate(self) -> None:
        self.assertIs(ConcernAccumulator(value=0.34).level, ConcernLevel.NOMINAL)
        self.assertIs(ConcernAccumulator(value=0.35).level, ConcernLevel.CONCERN)
        self.assertIs(ConcernAccumulator(value=0.59).level, ConcernLevel.CONCERN)
        self.assertIs(ConcernAccumulator(value=0.60).level, ConcernLevel.BREACH)
        acc = ConcernAccumulator(lam=0.5)
        for _ in range(20):
            acc = acc.observe(
                honest_failures=1, honest_total=1, centrality_spike=1.0
            )
        self.assertIs(acc.level, ConcernLevel.BREACH)
        self.assertLessEqual(acc.value, 1.0)

    def test_non_finite_inputs_degrade_safely(self) -> None:
        acc = ConcernAccumulator()
        self.assertEqual(acc.observe(centrality_spike=math.nan).value, 0.0)
        self.assertEqual(acc.observe(surprise_score=math.inf).value, 0.0)
        self.assertEqual(acc.observe(honest_failures=5, honest_total=0).value, 0.0)

    def test_raise_to_fuses_concern_conservatively(self) -> None:
        acc = ConcernAccumulator(lam=0.25)
        raised = acc.raise_to(ConcernLevel.CONCERN)
        self.assertEqual(raised.value, acc.concern_threshold)
        self.assertEqual(raised.raise_to(ConcernLevel.NOMINAL).value, raised.value)
        breach = raised.raise_to(ConcernLevel.BREACH)
        self.assertEqual(breach.value, acc.breach_threshold)
        with self.assertRaises(TypeError):
            acc.raise_to("breach")  # type: ignore[arg-type]

    def test_invalid_configuration_is_rejected(self) -> None:
        for kwargs in (
            {"lam": 0.0},
            {"lam": 1.5},
            {"lam": math.nan},
            {"concern_threshold": 0.8, "breach_threshold": 0.4},
            {"value": math.nan},
            {"value": 1.5},
        ):
            with self.assertRaises(ValueError):
                ConcernAccumulator(**kwargs)  # type: ignore[arg-type]


class TestSwarmCellModes(unittest.TestCase):
    def test_default_cell_is_divergent_with_muted_evaluators(self) -> None:
        cell = SwarmCell()
        self.assertIs(cell.mode, CellMode.DIVERGENT)
        self.assertTrue(cell.evaluators_muted)
        self.assertEqual(cell.round_index, 0)
        self.assertTrue(cell.can_spawn_child)
        for kwargs in (
            {"r_dwell": 0},
            {"r_dwell": 3, "max_divergent_rounds": 2},
            {"tau_sat": 0.0},
            {"tau_sat": 1.5},
            {"c_dwell": 0},
        ):
            with self.assertRaises(ValueError):
                SwarmCell(**kwargs)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SwarmCell(mode="divergent")  # type: ignore[arg-type]

    def test_diverse_pool_stays_divergent_until_budget_is_spent(self) -> None:
        cell = SwarmCell(r_dwell=2, tau_sat=0.15, max_divergent_rounds=4)
        diverse = (
            _glyph("river", "artery", (("bed_load", "plaque"), ("bank", "wall"))),
            _glyph(
                "firebreak",
                "checkpoint",
                (("fuel_gap", "density"), ("wind", "gradient")),
                suffix="b",
            ),
        )
        observation = CellObservation(candidate_glyphs=diverse)
        cell = cell.step(observation)
        self.assertIs(cell.mode, CellMode.DIVERGENT)
        self.assertEqual(cell.divergent_rounds, 1)
        self.assertEqual(cell.diversity(), 1.0)
        cell = cell.step(observation)
        self.assertIs(cell.mode, CellMode.DIVERGENT)
        self.assertEqual(cell.divergent_rounds, 2)
        cell = cell.step(observation)
        self.assertIs(cell.mode, CellMode.DIVERGENT)
        self.assertEqual(cell.divergent_rounds, 3)
        cell = cell.step(observation)
        self.assertIs(cell.mode, CellMode.CONVERGENT)
        self.assertFalse(cell.evaluators_muted)
        self.assertEqual(cell.divergent_rounds, 0)
        self.assertEqual(cell.round_index, 4)

    def test_saturated_diversity_switches_at_r_dwell(self) -> None:
        cell = SwarmCell(r_dwell=2, tau_sat=0.6, max_divergent_rounds=6)
        repeated_pairs = (("bed_load", "plaque"), ("bank", "wall"))
        narrow = (
            _glyph("river", "artery", repeated_pairs),
            _glyph("stream", "vein", repeated_pairs, suffix="clone"),
        )
        observation = CellObservation(candidate_glyphs=narrow)
        cell = cell.step(observation)
        self.assertIs(cell.mode, CellMode.DIVERGENT)
        self.assertLess(cell.diversity(), 0.6)
        self.assertAlmostEqual(cell.diversity(), 0.5, places=9)
        cell = cell.step(observation)
        self.assertIs(cell.mode, CellMode.CONVERGENT)
        self.assertEqual(cell.divergent_rounds, 0)

    def test_muted_evaluators_accept_then_convergent_audits_strictly(self) -> None:
        bad = _invalid_glyph()
        good = _glyph()
        self.assertFalse(audit_analogy(bad))
        self.assertTrue(audit_analogy(good))

        muted = SwarmCell().step(CellObservation(candidate_glyphs=(bad,)))
        self.assertIs(muted.mode, CellMode.DIVERGENT)
        self.assertEqual(len(muted.glyphs), 1)
        self.assertEqual(muted.rejected_mappings, 0)
        self.assertEqual(muted.glyphs[0].digest(), bad.digest())

        audit_cell = SwarmCell(mode=CellMode.CONVERGENT, r_dwell=1)
        audited = audit_cell.step(CellObservation(candidate_glyphs=(bad, good)))
        self.assertEqual(len(audited.glyphs), 1)
        self.assertEqual(audited.rejected_mappings, 1)
        self.assertEqual(audited.glyphs[0].digest(), good.digest())
        # c_dwell = 1 -> the audit round completes and the cell diverges again.
        self.assertIs(audited.mode, CellMode.DIVERGENT)
        quiet = SwarmCell(mode=CellMode.CONVERGENT).step(
            CellObservation(candidate_glyphs=(good,))
        )
        self.assertGreater(audited.concern.value, quiet.concern.value)

    def test_convergent_audit_can_dwell_for_multiple_rounds(self) -> None:
        cell = SwarmCell(mode=CellMode.CONVERGENT, c_dwell=2)
        cell = cell.step(CellObservation(candidate_glyphs=(_glyph(),)))
        self.assertIs(cell.mode, CellMode.CONVERGENT)
        self.assertEqual(cell.convergent_rounds, 1)
        cell = cell.step(CellObservation(candidate_glyphs=(_glyph(),)))
        self.assertIs(cell.mode, CellMode.DIVERGENT)

    def test_diversity_helper_is_deterministic(self) -> None:
        self.assertEqual(marginal_variable_map_diversity(()), 0.0)
        shared = (("x", "y"), ("p", "q"))
        pool = (
            _glyph("a", "b", shared),
            _glyph("c", "d", shared, suffix="clone"),
        )
        self.assertEqual(marginal_variable_map_diversity(pool), 0.5)
        self.assertEqual(
            marginal_variable_map_diversity(pool),
            marginal_variable_map_diversity(pool),
        )
        single = (_glyph(),)
        self.assertEqual(marginal_variable_map_diversity(single), 1.0)

    def test_steps_are_fully_deterministic(self) -> None:
        observations = (
            CellObservation(candidate_glyphs=(_glyph(),)),
            CellObservation(
                candidate_glyphs=(_glyph("stream", "vein", suffix="2"),),
                honest_failures=1,
                honest_total=2,
                surprise_score=0.5,
            ),
            CellObservation(candidate_glyphs=(_invalid_glyph(),)),
        )
        left = SwarmCell(r_dwell=1)
        right = SwarmCell(r_dwell=1)
        for observation in observations:
            left = left.step(observation)
            right = right.step(observation)
        self.assertEqual(left, right)


class TestSwarmCellBoundariesAndDepth(unittest.TestCase):
    def test_boundary_record_only_carries_compressed_records(self) -> None:
        record = CellBoundaryRecord(
            glyphs=(_glyph(),),
            tablets=(_tablet(),),
            concern=ConcernLevel.CONCERN,
        )
        self.assertEqual(len(record.glyphs), 1)
        with self.assertRaises(TypeError):
            CellBoundaryRecord(glyphs=("raw transcript",))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CellBoundaryRecord(tablets=({"raw": "transcript"},))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CellBoundaryRecord(concern="nominal")  # type: ignore[arg-type]
        too_many_glyphs = (_glyph(),) * (MAX_CELL_GLYPHS + 1)
        with self.assertRaises(ValueError):
            CellBoundaryRecord(glyphs=too_many_glyphs)
        too_many_tablets = (_tablet(),) * (MAX_CELL_TABLETS + 1)
        with self.assertRaises(ValueError):
            CellBoundaryRecord(tablets=too_many_tablets)

    def test_ingest_rejects_raw_payloads_and_fuses_concern(self) -> None:
        source = SwarmCell(mode=CellMode.CONVERGENT, c_dwell=5)
        for _ in range(2):
            source = source.step(
                CellObservation(
                    candidate_glyphs=(_invalid_glyph(), _glyph()),
                    tablets=(_tablet(3),),
                    centrality_spike=1.0,
                )
            )
        record = source.emit()
        self.assertIsInstance(record, CellBoundaryRecord)
        self.assertEqual(len(record.glyphs), 1)
        self.assertEqual(len(record.tablets), 1)
        self.assertIs(record.concern, source.concern.level)
        target = SwarmCell()
        with self.assertRaises(TypeError):
            target.ingest({"raw_transcript": "..."})  # type: ignore[arg-type]
        merged = target.ingest(record)
        self.assertEqual(len(merged.glyphs), len(record.glyphs))
        self.assertEqual(
            merged.concern.value,
            max(target.concern.value, source.concern.concern_threshold),
        )
        self.assertEqual(merged.concern.level, record.concern)

    def test_depth_is_hard_capped_at_two(self) -> None:
        self.assertEqual(MAX_CELL_DEPTH, 2)
        root = SwarmCell().step(CellObservation(candidate_glyphs=(_glyph(),)))
        child = root.spawn_child()
        self.assertEqual(child.depth, 1)
        self.assertEqual(child.glyphs, root.glyphs)
        self.assertEqual(child.concern.level, root.concern.level)
        grandchild = child.spawn_child()
        self.assertEqual(grandchild.depth, 2)
        self.assertFalse(grandchild.can_spawn_child)
        with self.assertRaises(RecursionDepthError):
            grandchild.spawn_child()
        with self.assertRaises(ValueError):
            SwarmCell(depth=MAX_CELL_DEPTH + 1)
        with self.assertRaises(ValueError):
            SwarmCell(depth=-1)
        with self.assertRaises(TypeError):
            SwarmCell(depth=True)  # type: ignore[arg-type]

    def test_children_never_receive_more_than_boundary_fields(self) -> None:
        record_fields = tuple(CellBoundaryRecord.__dataclass_fields__.keys())
        self.assertEqual(record_fields, ("glyphs", "tablets", "concern"))
        parent = SwarmCell()
        child = parent.spawn_child()
        self.assertEqual(child.glyphs, parent.glyphs)
        self.assertEqual(child.tablets, parent.tablets)
        self.assertEqual(child.round_index, 0)
        self.assertIs(child.mode, CellMode.DIVERGENT)


if __name__ == "__main__":
    unittest.main()
