"""M1: the clay-tablet protocol and the oral archive.

Three claims are under test, and they are the ones a reviewer should doubt:

* a sealed tablet is **tamper-evident** — one canonical SHA-256 over the payload,
  no per-field hashes, and any mutation flips ``valid`` to False;
* the Kiln Gate **refuses** a tablet below fold 8 / ``d_eff`` 2.4, and the Trecena
  gate refuses a 13-day window that is not good enough;
* what goes into SQLite comes back byte-identical, so Generation II inherits the
  same обычно not — the same artefact, not a re-derivation.
"""

from __future__ import annotations

import unittest
import shutil
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import dataclasses
import math
from singing_circle.daykeeper.contracts import BiomeSnapshot
from singing_circle.daykeeper.protocol import (
    ClayTablet,
    GlyphUtterance,
    IntentGlyph,
    fire_clay_tablet,
    validate_utterance,
    verify_and_render_tablet,
)
from singing_circle._engine.tribe.oral_archive import OralArchive, evaluate_trecena

def _snapshot(names: tuple[str, ...] = ("Ix", "Kal", "Nim")) -> BiomeSnapshot:
    return BiomeSnapshot(
        biome_name="river_clay",
        day_index=137,
        surplus_food=0.42,
        is_wayeb=True,
        tzolkin_label="4 Ahau",
        agent_names=names,
        novelty_n=0.72,
        velocity_dn=0.021,
        d_eff=2.83,
    )

def _tablet() -> ClayTablet:
    snap = _snapshot()
    return fire_clay_tablet(
        snap=snap,
        novelty_n=snap.novelty_n,
        velocity_dn=snap.velocity_dn,
        d_eff=snap.d_eff,
        loom_seed=(7, 11, 13),
        motif_tones=(0, 2, 4),
        covenant_id="sacred_commons_larder",
        preserved_skills=("weir_building", "clay_firing"),
        epoch_title="The First Larder",
        epoch_verse="What spoiled, we gave away.",
    )

def _utterance(**over: object) -> GlyphUtterance:
    base = {
        "sender_biome": "river_clay",
        "target_biome": "brine_flats",
        "day_index": 137,
        "intent": IntentGlyph.OFFER_FEAST,
        "motif_tones": (0, 2, 4, 1),
        "loom_seed": (1, 2, 3),
        "novelty_n": 0.72,
    }
    base.update(over)
    return GlyphUtterance(**base)  # type: ignore[arg-type]

def _rising(n: int = 13) -> list[float]:
    """A Trecena window that improves steadily: 12 positive deltas, +0.10 net."""
    return [0.40 + 0.10 * i / (n - 1) for i in range(n)]

class TestPortedProtocolAndArchivePy(unittest.TestCase):
    def test_a_fresh_tablet_verifies(self) -> None:
        valid, fold, grid = verify_and_render_tablet(_tablet())
        assert valid is True
        assert fold == 8
        assert len(grid) == 16 and len(grid[0]) == 16

    def test_any_mutated_field_fails_verification(self) -> None:
        for field, value in [
        ("origin_biome", "brine_flats"),
        ("fired_day", 138),
        ("tzolkin_label", "5 Imix"),
        ("loom_fold", 12),
        ("loom_seed", (7, 11, 14)),
        ("novelty_n", 0.71),
        ("velocity_dn", 0.022),
        ("d_eff", 2.84),
        ("motif_tones", (0, 2, 3)),
        ("covenant_id", "crock_vaulting"),
        ("preserved_skills", ("clay_firing",)),
        ("lineage_names", ("Ix", "Nim", "Kal")),
        ("epoch_title", "The Second Larder"),
        ("epoch_verse", "What spoiled, we kept."),
        ("schema_version", "0.9"),
    ]:
            with self.subTest(field=field, value=value):
                tampered = dataclasses.replace(_tablet(), **{field: value})
                valid, _fold, _grid = verify_and_render_tablet(tampered)
                assert valid is False, f"mutating {field} must be detected"

    def test_resealing_a_mutation_yields_a_different_valid_hash(self) -> None:
        """A hash gate detects change, it does not prevent forgery. Say so."""
        original = _tablet()
        altered = dataclasses.replace(original, epoch_verse="A new verse.")
        resealed = fire_clay_tablet(
            snap=_snapshot(),
            novelty_n=altered.novelty_n,
            velocity_dn=altered.velocity_dn,
            d_eff=altered.d_eff,
            loom_seed=altered.loom_seed,
            motif_tones=altered.motif_tones,
            covenant_id=altered.covenant_id,
            preserved_skills=altered.preserved_skills,
            epoch_title=altered.epoch_title,
            epoch_verse=altered.epoch_verse,
        )
        assert resealed.tablet_hash != original.tablet_hash
        assert verify_and_render_tablet(resealed)[0] is True

    def test_lineage_names_are_sorted_on_the_tablet(self) -> None:
        tablet = _tablet()
        assert tablet.lineage_names == tuple(sorted(tablet.lineage_names))
        assert tablet.preserved_skills == tuple(sorted(tablet.preserved_skills))

    def test_differently_ordered_names_hash_identically(self) -> None:
        a = fire_clay_tablet(
            snap=_snapshot(("Ix", "Kal", "Nim")), novelty_n=0.72, velocity_dn=0.021,
            d_eff=2.83, loom_seed=(7, 11, 13), motif_tones=(0, 2, 4),
            covenant_id=None, preserved_skills=("a", "b"), epoch_title="t", epoch_verse="v",
        )
        b = fire_clay_tablet(
            snap=_snapshot(("Nim", "Ix", "Kal")), novelty_n=0.72, velocity_dn=0.021,
            d_eff=2.83, loom_seed=(7, 11, 13), motif_tones=(0, 2, 4),
            covenant_id=None, preserved_skills=("b", "a"), epoch_title="t", epoch_verse="v",
        )
        assert a.lineage_names == b.lineage_names
        assert a.tablet_hash == b.tablet_hash

    def test_kiln_gate_refuses_a_low_fold(self) -> None:
        with self.assertRaisesRegex(ValueError, "Kiln Gate"):
            fire_clay_tablet(
                snap=_snapshot(), novelty_n=0.50, velocity_dn=0.0, d_eff=2.9,
                loom_seed=(1, 2, 3), motif_tones=(0, 1), covenant_id=None,
                preserved_skills=(), epoch_title="t", epoch_verse="v",
            )

    def test_kiln_gate_refuses_low_d_eff_and_quotes_it(self) -> None:
        with self.assertRaisesRegex(ValueError, "2.20"):
            fire_clay_tablet(
                snap=_snapshot(), novelty_n=0.72, velocity_dn=0.0, d_eff=2.20,
                loom_seed=(1, 2, 3), motif_tones=(0, 1), covenant_id=None,
                preserved_skills=(), epoch_title="t", epoch_verse="v",
            )

    def test_honest_utterance_passes(self) -> None:
        ok, reason = validate_utterance(_utterance(), _snapshot())
        assert ok, reason

    def test_feast_without_surplus_is_refused(self) -> None:
        hungry = dataclasses.replace(_snapshot(), surplus_food=0.10)
        ok, reason = validate_utterance(_utterance(), hungry)
        assert not ok and "0.15" in reason

    def test_covenant_outside_wayeb_is_refused(self) -> None:
        ordinary = dataclasses.replace(_snapshot(), is_wayeb=False)
        ok, reason = validate_utterance(
            _utterance(intent=IntentGlyph.PROPOSE_COVENANT), ordinary
        )
        assert not ok and "Wayeb" in reason

    def test_gift_without_tablet_is_refused(self) -> None:
        ok, reason = validate_utterance(_utterance(intent=IntentGlyph.GIFT_TABLET), _snapshot())
        assert not ok and "tablet" in reason

    def test_motif_length_and_range_are_validated(self) -> None:
        ok, _ = validate_utterance(_utterance(motif_tones=(0, 1)), _snapshot())
        assert not ok
        ok, _ = validate_utterance(_utterance(motif_tones=(0, 2, 9)), _snapshot())
        assert not ok

    def test_trecena_gate_accepts_a_good_window(self) -> None:
        ok, reason = evaluate_trecena(_rising(), [2.8] * 13)
        assert ok, reason

    def test_trecena_gate_rejects_too_few_positive_days(self) -> None:
        flat = _rising()
        flat[6:] = [flat[5]] * (len(flat) - 6)  # only 5-6 positive deltas
        ok, reason = evaluate_trecena(flat, [2.8] * 13)
        assert not ok and "positive" in reason

    def test_trecena_gate_rejects_insufficient_growth(self) -> None:
        shallow = [0.40 + 0.03 * i / 12 for i in range(13)]
        ok, reason = evaluate_trecena(shallow, [2.8] * 13)
        assert not ok and "growth" in reason

    def test_trecena_gate_rejects_low_d_eff(self) -> None:
        ok, reason = evaluate_trecena(_rising(), [2.2] * 13)
        assert not ok and "d_eff" in reason

    def test_trecena_gate_rejects_turbulence(self) -> None:
        noisy = _rising()
        noisy[4] = math.nan
        ok, reason = evaluate_trecena(noisy, [2.8] * 13)
        assert not ok and "finite" in reason

    def test_trecena_gate_rejects_a_wrong_length_window(self) -> None:
        ok, reason = evaluate_trecena(_rising(10), [2.8] * 10)
        assert not ok and "13" in reason

    def test_sqlite_round_trip_preserves_the_sealed_tablet(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        path = tmp_path / "archive.sqlite"
        tablet = _tablet()
        with OralArchive(path) as archive:
            archive.seal(tablet)
        with OralArchive(path) as archive:
            restored = archive.load(tablet.tablet_hash)
        assert restored == tablet
        assert verify_and_render_tablet(restored)[0] is True

    def test_schema_migrations_records_version_one(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        path = tmp_path / "archive.sqlite"
        with OralArchive(path):
            pass
        import sqlite3

        with sqlite3.connect(path) as conn:
            rows = conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()
        assert [row[0] for row in rows] == [1]

    def test_sealing_the_same_tablet_twice_is_idempotent(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        path = tmp_path / "archive.sqlite"
        tablet = _tablet()
        with OralArchive(path) as archive:
            archive.seal(tablet)
            archive.seal(tablet)
            assert len(archive.all_tablets()) == 1

    def test_generation_two_bootstrap_inherits_the_newest_epoch(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        path = tmp_path / "archive.sqlite"
        tablet = _tablet()
        with OralArchive(path) as archive:
            archive.seal(tablet)
            legacy = archive.bootstrap_generation_two()
        assert legacy["preserved_skills"] == list(tablet.preserved_skills)
        assert legacy["lineage_names"] == list(tablet.lineage_names)
        assert legacy["epoch_title"] == tablet.epoch_title


if __name__ == "__main__":
    unittest.main()
