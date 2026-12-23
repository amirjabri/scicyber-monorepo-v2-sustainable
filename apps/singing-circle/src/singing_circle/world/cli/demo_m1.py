"""Milestone 1 evidence: fire a tablet, tamper with it, refuse a weak window.

Run with::

    .venv/bin/python -m singing_circle.world.cli.demo_m1

It prints only numbers the code measured: the gate's own fold, the digest that
changed when a field was edited, and the reason a 13-day window was refused.
"""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path

from singing_circle.daykeeper.contracts import SCHEMA_VERSION, BiomeSnapshot
from singing_circle.daykeeper.loom import render_loom_ascii
from singing_circle.daykeeper.protocol import (
    GlyphUtterance,
    IntentGlyph,
    fire_clay_tablet,
    validate_utterance,
    verify_and_render_tablet,
)
from singing_circle._engine.tribe.oral_archive import OralArchive, evaluate_trecena


def _rule(title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))


def _snapshot() -> BiomeSnapshot:
    return BiomeSnapshot(
        biome_name="river_clay",
        day_index=137,
        surplus_food=0.42,
        is_wayeb=True,
        tzolkin_label="4 Ahau",
        agent_names=("Nim", "Ix", "Kal"),
        novelty_n=0.72,
        velocity_dn=0.021,
        d_eff=2.83,
    )


def main() -> int:
    snap = _snapshot()
    _rule(f"contracts: SCHEMA_VERSION = {SCHEMA_VERSION}")

    tablet = fire_clay_tablet(
        snap=snap,
        novelty_n=snap.novelty_n,
        velocity_dn=snap.velocity_dn,
        d_eff=snap.d_eff,
        loom_seed=(7, 11, 13),
        motif_tones=(0, 2, 4, 1),
        covenant_id="sacred_commons_larder",
        preserved_skills=("weir_building", "clay_firing"),
        epoch_title="The First Larder",
        epoch_verse="What spoiled, we gave away.",
    )
    valid, fold, grid = verify_and_render_tablet(tablet)

    _rule("act 1 - a tablet is fired and verifies")
    print(f"fold          : {fold}")
    print(f"digest        : {tablet.tablet_hash}")
    print(f"lineage       : {list(tablet.lineage_names)}  (sorted on the way in)")
    print(f"skills        : {list(tablet.preserved_skills)}")
    print(f"valid         : {valid}")
    print(render_loom_ascii(grid))

    _rule("act 2 - one edited field is detected (no per-field hashes)")
    tampered = dataclasses.replace(tablet, epoch_verse="What spoiled, we kept.")
    bad_valid, bad_fold, _ = verify_and_render_tablet(tampered)
    print(f"edited verse  : {tampered.epoch_verse!r}")
    print(f"valid         : {bad_valid}   fold still renders: {bad_fold}")
    print("the API reports valid=False; it cannot name the field, because one")
    print("digest over the payload cannot attribute a change to a field.")

    _rule("act 3 - re-sealing is a new artefact, not a repair")
    resealed = fire_clay_tablet(
        snap=snap,
        novelty_n=snap.novelty_n,
        velocity_dn=snap.velocity_dn,
        d_eff=snap.d_eff,
        loom_seed=tablet.loom_seed,
        motif_tones=tablet.motif_tones,
        covenant_id=tablet.covenant_id,
        preserved_skills=tablet.preserved_skills,
        epoch_title=tablet.epoch_title,
        epoch_verse=tampered.epoch_verse,
    )
    print(f"old digest    : {tablet.tablet_hash}")
    print(f"new digest    : {resealed.tablet_hash}")
    print(f"new verifies  : {verify_and_render_tablet(resealed)[0]}")
    print("a hash gate detects change; it does not prevent forgery. That is why")
    print("the epoch is also archived and cross-checked by lineage.")

    _rule("act 4 - the Trecena gate")
    good = [0.40 + 0.10 * i / 12 for i in range(13)]
    ok, reason = evaluate_trecena(good, [2.8] * 13)
    print(f"13 improving days, +0.10 net, mean d_eff 2.80 -> {ok} ({reason})")
    flat = list(good)
    flat[6:] = [flat[5]] * 7
    weak_ok, weak_reason = evaluate_trecena(flat, [2.8] * 13)
    print(f"window stalls after day 6                     -> {weak_ok} ({weak_reason})")
    thin_ok, thin_reason = evaluate_trecena(good, [2.2] * 13)
    print(f"same window, mean d_eff 2.20                  -> {thin_ok} ({thin_reason})")

    _rule("act 5 - GL-HONEST-06 refuses what the world cannot support")
    utterance = GlyphUtterance(
        sender_biome="river_clay",
        target_biome="brine_flats",
        day_index=137,
        intent=IntentGlyph.OFFER_FEAST,
        motif_tones=(0, 2, 4, 1),
        loom_seed=(1, 2, 3),
        novelty_n=0.72,
    )
    print(f"intent has become a rule  -> {validate_utterance(utterance, snap)}")
    hungry = dataclasses.replace(snap, surplus_food=0.10)
    print(f"same intent, 0.10 surplus  -> {validate_utterance(utterance, hungry)}")

    _rule("act 6 - the archive is the artefact, not a copy of it")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "archive.sqlite"
        with OralArchive(path) as archive:
            archive.seal(tablet)
        with OralArchive(path) as archive:
            restored = archive.load(tablet.tablet_hash)
            legacy = archive.bootstrap_generation_two()
        print(f"reloaded identical : {restored == tablet}")
        print(f"still verifies     : {verify_and_render_tablet(restored)[0]}")
        print(f"generation II ROM  : {legacy['preserved_skills']}")
        print(f"inherited lineage  : {legacy['lineage_names']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
