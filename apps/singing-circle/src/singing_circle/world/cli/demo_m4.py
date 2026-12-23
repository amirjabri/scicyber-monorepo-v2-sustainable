"""Milestone 4 evidence: a headless 13-day circle that fires a Tablet.

Run with::

    .venv/bin/python -m singing_circle.world.cli.demo_m4

The run is deterministic (manual beat clock, injected seed and archive) and
prints only measured numbers: the analyzer pillars, the Trecena gate, the
tablet digest and what the SQLite archive inherited.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from singing_circle._engine.tribe import load_balance_config

from singing_circle.world.archive_store import ArchiveStore
from singing_circle.world.config import ServerConfig
from singing_circle.world.rooms import SeatView
from singing_circle.world.session import RoomSession

SEAT_SPECS: tuple[tuple[int, str, str, str], ...] = (
    (0, "Uma", "river_clay", "valley"),
    (1, "Kal", "brine_flats", "valley"),
    (2, "Nim", "oak_ridge", "valley"),
)
PHASES = (0, 2, 4, 6, 8, 10)
STONES = (0, 2, 4, 1, 3, 0)


def _rule(title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))


def main() -> int:
    balance = load_balance_config()
    seats = tuple(
        SeatView(index, name, biome, role, True)
        for index, name, biome, role in SEAT_SPECS
    )

    def views() -> tuple[SeatView, ...]:
        return seats

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "oral_archive.sqlite"
        config = ServerConfig(
            seed=11,
            start_day=348,
            manual_clock=True,
            archive_path=path,
        )
        archive = ArchiveStore(path)
        session = RoomSession(
            "demo", views, config=config, balance=balance, archive=archive
        )

        _rule("act 1 - seats and legal rituals")
        for seat in session.state()["seats"][:3]:
            print(
                f"seat {seat['seat']} {seat['name']:<4} {seat['biome']:<12} "
                f"legal {seat['legal']}"
            )

        _rule("act 2 - thirteen sung days (drought, feast, bloom)")
        tablet_outcome = None
        for day in range(13):
            if day == 0:
                warned = session.submit_glyph(
                    1, "warn_drought", "brine_flats", (0, 2, 4, 1), None
                )
                print(f"day  1 warn_drought -> {warned.accepted} ({warned.reason})")
            offered = session.submit_glyph(
                0, "offer_feast", "brine_flats", (0, 2, 4, 1), None
            )
            if day == 0:
                print(f"day  1 offer_feast -> {offered.accepted} ({offered.reason})")
            for beat in range(16):
                if beat in PHASES:
                    index = PHASES.index(beat)
                    session.ingest_note(index % 3, STONES[index])
                for outcome in session.advance_beats(1):
                    if outcome.tablet is not None:
                        tablet_outcome = outcome
                    print(
                        f"day {outcome.day:>2} bloom {outcome.state['circle']['bloom']:.3f} "
                        f"d_eff {outcome.state['circle']['d_eff']:.3f} "
                        f"coh {outcome.metrics.phase_coherence:.3f} "
                        f"interlocks {outcome.metrics.interlock_count:>2} "
                        f"{outcome.state['alpha']['regime']:<10} "
                        f"wayeb {outcome.state['wayeb']!s:<5} gate {outcome.gate}"
                    )

        _rule("act 3 - the Trecena tablet")
        if tablet_outcome is None or tablet_outcome.tablet is None:
            print("no tablet fired")
            return 1
        tablet = tablet_outcome.tablet
        print(f"fired day      : {tablet.fired_day}")
        print(f"digest         : {tablet.tablet_hash}")
        print(f"covenant       : {tablet.covenant_id}")
        print(f"skills         : {list(tablet.preserved_skills)}")
        print(f"fold           : {tablet_outcome.tablet_event and tablet_outcome.tablet_event['fold']}")
        print(f"verified       : {tablet_outcome.state['archive']['latest'] == tablet.tablet_hash}")
        print(f"trecena        : {tablet_outcome.tablet_event and tablet_outcome.tablet_event['trecena']}")

        _rule("act 4 - the archive is the artefact")
        print(f"tablets        : {archive.count('demo')}")
        record = archive.latest("demo")
        print(f"payload sha256 : {record.payload_sha256 if record else None}")
        print(f"parent lineage : {record.parent_hash if record else None}")
        legacy = archive.bootstrap("demo")
        print(f"generation II  : {legacy['preserved_skills']}")
        print(f"lineage names  : {legacy['lineage_names']}")
        archive.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
