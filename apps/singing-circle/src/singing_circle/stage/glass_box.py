"""Read-only Glass-Box trace sidecar (``trace.jsonl``) for Tier-3 observability.

The sidecar is strictly observational: it records downward cues emitted by
``ShamanicRitualEngine`` and never writes back into the engine.  Trace records
are canonical JSONL (sorted keys, compact separators), deterministic, finite
sanitized, and free of wall-clock/random state.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Self

from singing_circle.daykeeper import canonical_json_bytes
from singing_circle._engine.tribe import (
    SCENARIOS,
    DownwardCue,
    RitualPhase,
    ShamanicRitualEngine,
)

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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    name = args.scenario or args.scenario_pos or "hocket"
    trace_path = args.trace_path or args.trace_pos or f"{str(name).lower()}.trace.jsonl"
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
    "PHASE_NAMES",
    "TRACE_RECORD_FIELDS",
    "TraceWriter",
    "build_parser",
    "canonical_trace_line",
    "cue_to_trace_record",
    "main",
    "read_trace_jsonl",
    "run_synthetic_scenario",
    "summarize_trace",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

