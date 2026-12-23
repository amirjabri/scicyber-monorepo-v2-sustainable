"""Milestone 3 evidence: a short stepped topology -> steering -> trace run.

Run with::

    .venv/bin/python -m singing_circle.world.cli.demo_m3
"""

from __future__ import annotations

import json
import random
import tempfile
from pathlib import Path

from singing_circle.daykeeper.contracts import BiomeSnapshot
from singing_circle.daykeeper.protocol import IntentGlyph
from singing_circle._engine.scicyber import (
    ControllerConfig,
    GlyphRuleSet,
    Harness,
    HarnessOutcome,
    HyperspaceAlphaController,
    MockSteerableBackend,
    RetryConfig,
    SteeringDecision,
    StepTrace,
    TopologyState,
    TruthContext,
    write_step_trace,
)
from singing_circle._engine.tribe import (
    WorldRunner,
    glyphlang_truth_validator,
    load_balance_config,
    snapshot_to_topology,
)
from singing_circle._engine.tribe.world import AGENTS

SEED = 7
DAYS = 8


def _rule(title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))


def _proposal(intent: IntentGlyph, day: int, **extra: object) -> str:
    fields: dict[str, object] = {
        "sender": "river_clay",
        "target": "brine_flats",
        "day": day,
        "loom_seed": [1, 2, 3],
        "novelty": 0.72,
    }
    fields.update(extra)
    return json.dumps(
        {
            "symbol": intent.value,
            "tones": [0, 2, 4, 1],
            "fields": fields,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _topology(snapshot: dict, config) -> tuple[BiomeSnapshot, TopologyState]:
    biomes = snapshot["biomes"]
    river = next(biome for biome in biomes if biome["name"] == "river_clay")
    novelty = sum(
        (row["eff_dim"] - 1.0) / 4.0 for row in snapshot["memes"].values()
    ) / len(snapshot["memes"])
    eco = sum(biome["eco"] for biome in biomes) / len(biomes)
    famine = sum(
        1 for biome in biomes if biome["surplus"] < config.ecology.famine_threshold
    ) / len(biomes)
    biome_snapshot = BiomeSnapshot(
        biome_name="river_clay",
        day_index=snapshot["day"],
        surplus_food=river["surplus"],
        is_wayeb=snapshot["wayeb"],
        tzolkin_label=f"day {snapshot['day']}",
        agent_names=AGENTS,
        novelty_n=novelty,
        velocity_dn=0.0,
        d_eff=0.0,
        eco=eco,
        trust_cut=snapshot["trust"]["weakest_cut"][2],
    )
    topology = snapshot_to_topology(
        biome_snapshot,
        fiedler=snapshot["trust"]["lam2"],
        mean_trust=snapshot["trust"]["mean"],
        clash_phi=snapshot["phi"],
        famine_stress=famine,
    )
    return biome_snapshot, topology


def main() -> int:
    config = load_balance_config()
    runner = WorldRunner.boot(SEED)
    backend = MockSteerableBackend(
        (
            _proposal(IntentGlyph.OFFER_FEAST, 0),
            _proposal(IntentGlyph.PROPOSE_COVENANT, 0),
            _proposal(IntentGlyph.GIFT_TABLET, 0, attached_tablet_hash="demo-tablet"),
        ),
        random.Random(SEED),
    )
    rules = GlyphRuleSet(
        allowed_symbols=frozenset(intent.value for intent in IntentGlyph),
        truth_validator=glyphlang_truth_validator,
    )
    harness = Harness(
        backend=backend,
        controller=HyperspaceAlphaController(ControllerConfig()),
        rules=rules,
        retry=RetryConfig(base_delay_s=0.0),
        sleep_fn=lambda _delay: None,
    )

    rows: list[tuple[int, TopologyState, SteeringDecision, HarnessOutcome]] = []
    traces: list[StepTrace] = []
    before = random.getstate()
    for _ in range(DAYS):
        snapshot = runner.step_day()
        biome_snapshot, topology_state = _topology(snapshot, config)
        decision = harness.controller.decide(
            topology_state, is_technical_query=(snapshot["day"] % 4 == 0)
        )
        outcome = harness.run(
            f"day {snapshot['day']}",
            step=snapshot["day"],
            topology=topology_state,
            truth_context=TruthContext(
                resource_level=biome_snapshot.surplus_food,
                special_window=biome_snapshot.is_wayeb,
            ),
            is_technical_query=(snapshot["day"] % 4 == 0),
        )
        rows.append((snapshot["day"], topology_state, decision, outcome))
        traces.extend(outcome.traces)
    after = random.getstate()

    _rule(f"act 1 - topology and steering over {DAYS} days")
    for day, topology_state, decision, outcome in rows:
        print(
            f"day {day:>2}  lam2 {topology_state.lambda_2:.3f}  D_eff {topology_state.d_eff:.3f}  "
            f"coh {topology_state.coherence:.3f}  nov {topology_state.novelty:.3f}  "
            f"strain {topology_state.strain:.3f}  {decision.regime.value:<10} "
            f"alpha {decision.alpha:.3f}"
        )

    _rule("act 2 - accepted candidates and bounded retries")
    for day, _ignored_topology, _ignored_decision, outcome in rows:
        print(
            f"day {day:>2}  accepted {outcome.accepted!s:<5}  "
            f"attempts {outcome.attempts}  final alpha {outcome.final_alpha:.3f}"
        )

    _rule("act 3 - canonical jsonl trace")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "trace.jsonl"
        write_step_trace(path, traces)
        lines = path.read_text(encoding="utf-8").splitlines()
        print(f"canonical jsonl lines : {len(lines)}")
        print(f"first line            : {lines[0]}")
        print(f"last line             : {lines[-1]}")
        print(f"round-trips           : {all(json.loads(line) for line in lines)}")

    _rule("act 4 - the invariants held")
    alpha_values = [trace.alpha for trace in traces]
    bypass = [trace for trace in traces if trace.technical_bypass]
    print(f"alpha range           : [{min(alpha_values):.3f}, {max(alpha_values):.3f}]")
    print(f"technical bypass steps: {len(bypass)} (all alpha 0.0: "
          f"{all(trace.alpha == 0.0 for trace in bypass)})")
    print(f"global rng untouched  : {before == after}")
    print(f"rejections observed   : {sum(1 for trace in traces if not trace.accepted)}")
    print(f"distinct regimes      : {sorted({trace.regime for trace in traces})}")

    _rule("act 5 - synthetic regime sweep")
    sweep = [
        ("habit", TopologyState(coherence=0.9, novelty=0.0, strain=0.1)),
        ("metastable", TopologyState(coherence=0.9, novelty=0.45, strain=0.1)),
        ("optimal", TopologyState(coherence=0.9, novelty=0.8, strain=0.1)),
        ("turbulence", TopologyState(coherence=0.2, novelty=0.8, strain=0.8)),
    ]
    for label, sample in sweep:
        decision = harness.controller.decide(sample)
        print(f"{label:<10} -> {decision.regime.value:<10} alpha {decision.alpha:.3f}")
    technical = harness.controller.decide(sweep[2][1], is_technical_query=True)
    print(
        f"technical  -> {technical.regime.value:<10} alpha {technical.alpha:.3f} "
        f"(bypass {technical.technical_bypass})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
