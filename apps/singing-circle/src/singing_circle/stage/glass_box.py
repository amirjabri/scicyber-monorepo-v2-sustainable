"""Read-only Glass-Box trace sidecar (``trace.jsonl``) for Tier-3 observability.

The sidecar is strictly observational: it records downward cues emitted by
``ShamanicRitualEngine`` and never writes back into the engine.  Trace records
are canonical JSONL (sorted keys, compact separators), deterministic, finite
sanitized, and free of wall-clock/random state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Self

from glyphlang import AnalogicalGlyph, ClayTablet
from shamanic_engine import (
    VERDICT_BAD_MAP,
    VERDICT_DIVERGENT,
    VERDICT_PASS,
    AnalogyVerdict,
    epistemic_solidity,
    project_analogical_lexicon,
)
from singing_circle.daykeeper import canonical_json_bytes
from singing_circle._engine.tribe import (
    SCENARIOS,
    DownwardCue,
    RitualPhase,
    ShamanicRitualEngine,
)
from singing_circle.stage.lexicon_uniforms import pack_projection_ubo

TRACE_RECORD_FIELDS: tuple[str, ...] = (
    "step",
    "t_s",
    "phase",
    "unblocked",
    "trickster_active",
    "honest_gate_passed",
    "lineage_bloom_active",
    "ember_dim_factor",
    "perceptual_gain",
    "mandala_erosion",
    "ftle",
    "b_param",
    "cbf_min_slack",
    "cbf_intervened",
    "susceptibility_gain",
    "attractor_xyz",
    "n_glyphs",
    "n_bridges",
    "n_myths",
    "sealed_myth_hashes",
)
CRITICAL_FTLE_BAND = 0.02
PHASE_NAMES: tuple[str, ...] = tuple(phase.value for phase in RitualPhase)
LEXICON_PROJECTION_RECORD_FIELDS: tuple[str, ...] = (
    "phase_label",
    "honest_passed",
    "verdict_code",
    "loop_contraction",
    "solidity",
    "jitter_amp",
    "kula_circulation_ratio",
    "rupture_count",
    "mirror_component_count",
    "mirror_monolinear",
    "kintsugi_gold",
    "n_glyphs",
    "n_bridges",
    "n_myths",
    "ubo_bytes",
    "ubo_sha256",
)
_PROJECTION_DEMO_ALIASES: tuple[str, ...] = (
    "lexicon_projection",
    "lexicon-projection",
)


def _finite(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _nonneg_int(value: object, default: int = 0) -> int:
    try:
        number = int(value)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return default
    return max(0, number)


def cue_to_trace_record(
    cue: DownwardCue, *, step: int, t_s: float = 0.0
) -> dict[str, Any]:
    """Convert one ``DownwardCue`` into a deterministic trace record mapping."""
    if not isinstance(cue, DownwardCue):
        raise TypeError("cue must be a DownwardCue")
    hecde = cue.hecde
    grammar = cue.glyph_grammar
    if hecde is not None and len(hecde.attractor_xyz) == 3:
        attractor = [
            _finite(hecde.attractor_xyz[0]),
            _finite(hecde.attractor_xyz[1]),
            _finite(hecde.attractor_xyz[2]),
        ]
    else:
        attractor = [0.0, 0.0, 0.0]
    phase_value = getattr(cue.phase, "value", str(cue.phase))
    if grammar is not None:
        hashes = sorted(
            {
                str(myth.seal_sha256)
                for myth in grammar.myths
                if myth.seal_sha256
            }
        )
        n_glyphs = len(grammar.glyphs)
        n_bridges = len(grammar.bridges)
        n_myths = len(grammar.myths)
    else:
        hashes = []
        n_glyphs = n_bridges = n_myths = 0
    return {
        "step": _nonneg_int(step),
        "t_s": _finite(t_s, 0.0),
        "phase": str(phase_value),
        "unblocked": bool(cue.unblocked),
        "trickster_active": bool(cue.trickster_active),
        "honest_gate_passed": bool(cue.honest_gate_passed),
        "lineage_bloom_active": bool(cue.lineage_bloom_active),
        "ember_dim_factor": _finite(cue.ember_dim_factor, 1.0),
        "perceptual_gain": _finite(cue.perceptual_gain, 1.0),
        "mandala_erosion": _finite(cue.mandala_erosion, 0.0),
        "ftle": _finite(hecde.ftle, 0.0) if hecde is not None else 0.0,
        "b_param": _finite(hecde.b_param, 0.0) if hecde is not None else 0.0,
        "cbf_min_slack": (
            _finite(hecde.cbf_min_slack, 0.0) if hecde is not None else 0.0
        ),
        "cbf_intervened": bool(hecde.cbf_intervened) if hecde is not None else False,
        "susceptibility_gain": (
            _finite(hecde.susceptibility_gain, 1.0) if hecde is not None else 1.0
        ),
        "attractor_xyz": attractor,
        "n_glyphs": n_glyphs,
        "n_bridges": n_bridges,
        "n_myths": n_myths,
        "sealed_myth_hashes": hashes,
    }


def canonical_trace_line(record: Mapping[str, Any]) -> bytes:
    """One canonical JSONL line (newline terminated)."""
    return canonical_json_bytes(dict(record)) + b"\n"


class TraceWriter:
    """Canonical JSONL writer for Glass-Box records (read-only observer)."""

    def __init__(self, path: str | Path, *, append: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        mode = "ab" if append else "wb"
        self._handle = self.path.open(mode)
        self._closed = False
        self._next_step = 0
        self.records: list[dict[str, Any]] = []

    def write_record(self, record: Mapping[str, Any]) -> None:
        if self._closed:
            raise ValueError("TraceWriter is closed")
        if not isinstance(record, Mapping):
            raise TypeError("record must be a mapping")
        payload = dict(record)
        self._handle.write(canonical_trace_line(payload))
        self._handle.flush()
        self.records.append(payload)

    def write(
        self,
        cue: DownwardCue,
        *,
        step: int | None = None,
        t_s: float = 0.0,
    ) -> dict[str, Any]:
        if step is None:
            step_value = self._next_step
        else:
            step_value = _nonneg_int(step)
        record = cue_to_trace_record(cue, step=step_value, t_s=t_s)
        self.write_record(record)
        self._next_step = max(self._next_step, step_value + 1)
        return record

    def append(
        self,
        cue_or_record: DownwardCue | Mapping[str, Any],
        *,
        step: int | None = None,
        t_s: float = 0.0,
    ) -> dict[str, Any] | None:
        if isinstance(cue_or_record, Mapping):
            self.write_record(cue_or_record)
            return dict(cue_or_record)
        return self.write(cue_or_record, step=step, t_s=t_s)

    emit = write

    def flush(self) -> None:
        if not self._closed:
            self._handle.flush()

    def close(self) -> None:
        if not self._closed:
            self._handle.close()
            self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def read_trace_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a canonical ``trace.jsonl`` file into validated record mappings."""
    target = Path(path)
    records: list[dict[str, Any]] = []
    with open(target, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                decoded = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid trace JSON at line {line_number}: {exc}"
                ) from exc
            if not isinstance(decoded, dict):
                raise ValueError(  # noqa: TRY004 - malformed trace payload
                    f"trace line {line_number} must be a JSON object"
                )
            records.append(decoded)
    return records


def _validated_records(
    records: Iterable[Mapping[str, Any]]
) -> list[Mapping[str, Any]]:
    items: list[Mapping[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        items.append(record)
    return items


def summarize_trace(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Structured observational diagnostics for one trace sequence."""
    items = _validated_records(records)
    count = len(items)
    phase_counts: dict[str, int] = {name: 0 for name in PHASE_NAMES}
    for record in items:
        name = str(record.get("phase", ""))
        phase_counts[name] = phase_counts.get(name, 0) + 1
    phase_dwell = {
        name: (value / count if count else 0.0)
        for name, value in phase_counts.items()
    }
    ftle_values = [_finite(record.get("ftle"), 0.0) for record in items]
    if ftle_values:
        ftle_min = min(ftle_values)
        ftle_max = max(ftle_values)
        ftle_mean = sum(ftle_values) / len(ftle_values)
        critical = sum(
            1
            for value in ftle_values
            if abs(value) <= CRITICAL_FTLE_BAND
        ) / count
    else:
        ftle_min = ftle_mean = ftle_max = 0.0
        critical = 0.0
    cbf_count = sum(1 for record in items if bool(record.get("cbf_intervened")))
    slack_values = [
        _finite(record.get("cbf_min_slack"), 0.0) for record in items
    ]
    min_slack = min(slack_values) if slack_values else 0.0
    trickster_count = sum(
        1 for record in items if bool(record.get("trickster_active"))
    )
    peak_glyphs = max(
        (_nonneg_int(record.get("n_glyphs"), 0) for record in items),
        default=0,
    )
    peak_bridges = max(
        (_nonneg_int(record.get("n_bridges"), 0) for record in items),
        default=0,
    )
    peak_myths = max(
        (_nonneg_int(record.get("n_myths"), 0) for record in items),
        default=0,
    )
    sealed_hashes: set[str] = set()
    for record in items:
        raw_hashes = record.get("sealed_myth_hashes", ())
        if isinstance(raw_hashes, (list, tuple)):
            for digest in raw_hashes:
                if isinstance(digest, str) and digest:
                    sealed_hashes.add(digest)
    unique_hashes = sorted(sealed_hashes)
    return {
        "n_steps": count,
        "steps": count,
        "phase_dwell_fractions": phase_dwell,
        "ftle_min": ftle_min,
        "ftle_mean": ftle_mean,
        "ftle_max": ftle_max,
        "ftle_fraction_in_critical_band": critical,
        "ftle": {
            "min": ftle_min,
            "mean": ftle_mean,
            "max": ftle_max,
            "fraction_in_critical_band": critical,
        },
        "cbf_intervention_count": cbf_count,
        "cbf_min_slack": min_slack,
        "cbf": {
            "intervention_count": cbf_count,
            "min_slack": min_slack,
        },
        "trickster_activation_count": trickster_count,
        "peak_glyphs": peak_glyphs,
        "peak_bridges": peak_bridges,
        "peak_myths": peak_myths,
        "unique_sealed_myth_hashes": unique_hashes,
    }


def _projection_demo_analogies() -> tuple[AnalogicalGlyph, ...]:
    """Two deterministic analogical glyphs shared by all three demo phases."""
    return (
        AnalogicalGlyph(
            source_domain="river_meander",
            target_domain="arterial_flow",
            shared_invariant="branching transport conserves flux",
            variable_map=(
                ("bed_load", "plaque_deposition"),
                ("bank_erosion", "vessel_wall_shear"),
            ),
            falsifier=(
                "if plaque deposition fails to track bed load in flume trials "
                "the map is void"
            ),
        ),
        AnalogicalGlyph(
            source_domain="firebreak",
            target_domain="immune_checkpoint",
            shared_invariant="culled corridors slow front propagation",
            variable_map=(
                ("fuel_gap", "checkpoint_density"),
                ("wind_shift", "cytokine_gradient"),
            ),
            falsifier=(
                "if checkpoint density fails to predict front speed in culture "
                "assays the map is void"
            ),
        ),
    )


def _projection_demo_tablets(
    analogies: Sequence[AnalogicalGlyph],
) -> tuple[ClayTablet, ...]:
    """Two surviving Tier-0 ``ClayTablet`` epochs for myth slots 1..2."""
    digests = tuple(analogy.digest() for analogy in analogies)
    return (
        ClayTablet(
            epoch=1,
            prev_tablet_digest="",
            surviving_glyph_digests=(digests[0],),
            invariant_summary="branching flux conservation",
            mean_kula_ratio=0.62,
            mean_ftle=0.14,
        ),
        ClayTablet(
            epoch=2,
            prev_tablet_digest="demo-epoch-1",
            surviving_glyph_digests=digests,
            invariant_summary="branching flux and corridor culling",
            mean_kula_ratio=0.78,
            mean_ftle=0.06,
        ),
    )


def _projection_phase_specs() -> tuple[dict[str, Any], ...]:
    """The three canonical ``lexicon_projection`` demo phases."""
    return (
        {
            "label": "a_verified_contraction",
            "verdicts": (
                AnalogyVerdict(
                    honest_passed=True,
                    loop_contraction=-0.72,
                    verdict_code=VERDICT_PASS,
                ),
                AnalogyVerdict(
                    honest_passed=True,
                    loop_contraction=-0.64,
                    verdict_code=VERDICT_PASS,
                ),
            ),
            "kula_circulation_ratio": 0.82,
            "rupture_count": 0,
            "seed_digest": "phase1-demo-a",
            "kintsugi_gold": False,
            "ritual_phase_id": 1.0,
            "epoch_progress": 0.20,
            "steering_alpha_l1": 0.10,
            "steering_alpha_l2": 0.05,
            "kuramoto_order_r": 0.92,
        },
        {
            "label": "b_rejected_divergence",
            "verdicts": (
                AnalogyVerdict(
                    honest_passed=False,
                    loop_contraction=0.42,
                    verdict_code=VERDICT_DIVERGENT,
                ),
                AnalogyVerdict(
                    honest_passed=False,
                    loop_contraction=0.31,
                    verdict_code=VERDICT_BAD_MAP,
                ),
            ),
            "kula_circulation_ratio": 0.31,
            "rupture_count": 2,
            "seed_digest": "phase1-demo-b",
            "kintsugi_gold": False,
            "ritual_phase_id": 3.0,
            "epoch_progress": 0.55,
            "steering_alpha_l1": 0.15,
            "steering_alpha_l2": 0.05,
            "kuramoto_order_r": 0.35,
        },
        {
            "label": "c_kintsugi_repair",
            "verdicts": (
                AnalogyVerdict(
                    honest_passed=True,
                    loop_contraction=-0.68,
                    verdict_code=VERDICT_PASS,
                    kintsugi_gold=True,
                    steered_l12=True,
                ),
                AnalogyVerdict(
                    honest_passed=True,
                    loop_contraction=-0.58,
                    verdict_code=VERDICT_PASS,
                    kintsugi_gold=True,
                ),
            ),
            "kula_circulation_ratio": 0.71,
            "rupture_count": 0,
            "seed_digest": "phase1-demo-c",
            "kintsugi_gold": True,
            "ritual_phase_id": 5.0,
            "epoch_progress": 0.90,
            "steering_alpha_l1": 0.20,
            "steering_alpha_l2": 0.10,
            "kuramoto_order_r": 0.88,
        },
    )


def run_lexicon_projection_demo(
    *,
    trace_path: str | Path = "lexicon_projection.trace.jsonl",
    time_s: float = 0.0,
) -> list[dict[str, Any]]:
    """Run the three-phase ``lexicon_projection`` demo into canonical JSONL.

    a: verified contracting PASS + monolinear mirror weave;
    b: rejected / diverging FAIL -> dashed wireframe + split mirror curve;
    c: third-party Kintsugi gold repair (gold bridges + restored weave).
    Records carry the packed 2,880-byte UBO SHA-256 (never raw bytes).
    """
    analogies = _projection_demo_analogies()
    tablets = _projection_demo_tablets(analogies)
    records: list[dict[str, Any]] = []
    with TraceWriter(Path(trace_path)) as writer:
        for spec in _projection_phase_specs():
            verdicts = spec["verdicts"]
            projection = project_analogical_lexicon(
                analogies,
                verdicts=verdicts,
                tablets=tablets,
                kula_circulation_ratio=float(spec["kula_circulation_ratio"]),
                rupture_count=int(spec["rupture_count"]),
                seed_digest=str(spec["seed_digest"]),
                steering_alpha_l1=float(spec["steering_alpha_l1"]),
                steering_alpha_l2=float(spec["steering_alpha_l2"]),
                kuramoto_order_r=float(spec["kuramoto_order_r"]),
                ritual_phase_id=float(spec["ritual_phase_id"]),
                epoch_progress=float(spec["epoch_progress"]),
            )
            ubo = pack_projection_ubo(projection, time_s=_finite(time_s, 0.0))
            lead = verdicts[0]
            solidity, jitter = epistemic_solidity(
                lead.loop_contraction, lead.honest_passed
            )
            record = {
                "phase_label": str(spec["label"]),
                "honest_passed": bool(lead.honest_passed),
                "verdict_code": int(lead.verdict_code),
                "loop_contraction": round(float(lead.loop_contraction), 6),
                "solidity": round(float(solidity), 6),
                "jitter_amp": round(float(jitter), 6),
                "kula_circulation_ratio": projection.kula_circulation_ratio,
                "rupture_count": projection.rupture_count,
                "mirror_component_count": int(projection.mirror_curve.component_count),
                "mirror_monolinear": bool(projection.mirror_curve.is_monolinear),
                "kintsugi_gold": bool(spec["kintsugi_gold"]),
                "n_glyphs": projection.n_glyphs,
                "n_bridges": projection.n_bridges,
                "n_myths": projection.n_myths,
                "ubo_bytes": len(ubo),
                "ubo_sha256": hashlib.sha256(ubo).hexdigest(),
            }
            writer.write_record(record)
            records.append(record)
    return records


def run_synthetic_scenario(
    name: str,
    *,
    steps: int | None = None,
    dt: float = 0.25,
    trace_path: str | Path = "glass_box.trace.jsonl",
) -> list[dict[str, Any]]:
    """Run a named synthetic scenario through ``ShamanicRitualEngine`` and write
    a read-only canonical ``trace.jsonl`` sidecar.  Returns the records."""
    key = str(name).lower()
    try:
        scenario_cls = SCENARIOS[key]
    except KeyError as exc:
        raise ValueError(f"unknown scenario {name!r}") from exc
    scenario = scenario_cls(dt=dt, steps=steps)
    engine = ShamanicRitualEngine()
    records: list[dict[str, Any]] = []
    target = Path(trace_path) if trace_path is not None else Path(f"{key}.trace.jsonl")
    with TraceWriter(target) as writer:
        for index, frame in enumerate(scenario.frames()):
            cue = engine.step(frame, scenario.dt)
            record = writer.write(
                cue, step=index, t_s=index * scenario.dt
            )
            records.append(record)
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="daykeeper-glass-box",
        description="Read-only Glass-Box trace runner for synthetic tribe scenarios",
    )
    parser.add_argument(
        "scenario_pos", nargs="?", default=None, help="autopilot|soloist|hocket|drought"
    )
    parser.add_argument("trace_pos", nargs="?", default=None, help="trace.jsonl path")
    parser.add_argument(
        "--scenario", "-s", dest="scenario", default=None, help="scenario name"
    )
    parser.add_argument("--steps", type=int, default=None, help="frame count")
    parser.add_argument("--dt", type=float, default=0.25, help="explicit step dt > 0")
    parser.add_argument(
        "--trace",
        "--trace-path",
        "-o",
        dest="trace_path",
        default=None,
        help="output trace.jsonl path",
    )
    parser.add_argument(
        "--lexicon-projection",
        dest="lexicon_projection",
        action="store_true",
        help="run the 3-phase LexiconProjection visual demo",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    name = args.scenario or args.scenario_pos or "hocket"
    trace_path = args.trace_path or args.trace_pos or f"{str(name).lower()}.trace.jsonl"
    if bool(getattr(args, "lexicon_projection", False)) or (
        str(name).lower() in _PROJECTION_DEMO_ALIASES
    ):
        demo_path = args.trace_path or args.trace_pos or "lexicon_projection.trace.jsonl"
        try:
            demo_records = run_lexicon_projection_demo(trace_path=demo_path)
        except (ValueError, TypeError, OSError) as exc:
            print(f"daykeeper-glass-box: {exc}", file=sys.stderr)
            return 2
        summary = {
            "n_phases": len(demo_records),
            "phase_labels": [record["phase_label"] for record in demo_records],
            "mirror_component_counts": [
                record["mirror_component_count"] for record in demo_records
            ],
            "ubo_bytes": [record["ubo_bytes"] for record in demo_records],
            "ubo_sha256": [record["ubo_sha256"] for record in demo_records],
        }
        print(canonical_json_bytes(summary).decode("utf-8"))
        return 0
    try:
        records = run_synthetic_scenario(
            name, steps=args.steps, dt=args.dt, trace_path=trace_path
        )
    except (ValueError, TypeError, OSError) as exc:
        print(f"daykeeper-glass-box: {exc}", file=sys.stderr)
        return 2
    summary = summarize_trace(records)
    print(canonical_json_bytes(summary).decode("utf-8"))
    return 0


__all__ = [
    "CRITICAL_FTLE_BAND",
    "LEXICON_PROJECTION_RECORD_FIELDS",
    "PHASE_NAMES",
    "TRACE_RECORD_FIELDS",
    "TraceWriter",
    "build_parser",
    "canonical_trace_line",
    "cue_to_trace_record",
    "main",
    "read_trace_jsonl",
    "run_lexicon_projection_demo",
    "run_synthetic_scenario",
    "summarize_trace",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

