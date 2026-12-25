"""Tier 3 adapter emitting ``LexiconProjection`` JSONL cassettes.

Uses only Tier 2 ``shamanic_engine`` (never imports ``apps/singing-circle``), so
the dialectic-lab can archive visual-lexicon projections alongside its own
proposal cassettes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from glyphlang import validate_analogical_glyph
from shamanic_engine import (
    VERDICT_DIVERGENT,
    VERDICT_PASS,
    AnalogyVerdict,
    LexiconProjection,
    project_analogical_lexicon,
)


class LexiconProjectionCassette:
    """Append-only JSONL cassette of LexiconProjection summary records."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @staticmethod
    def build_projection(
        payloads: Sequence[Mapping[str, Any]],
        *,
        admitted: Sequence[bool] | None = None,
        kula_circulation_ratio: float = 0.8,
        rupture_count: int = 0,
        seed_digest: str = "",
    ) -> LexiconProjection:
        glyphs = tuple(validate_analogical_glyph(payload) for payload in payloads)
        flags = list(admitted) if admitted is not None else [True] * len(glyphs)
        if len(flags) != len(glyphs):
            raise ValueError("admitted must align one-to-one with payloads")
        verdicts = tuple(
            AnalogyVerdict(
                honest_passed=bool(ok),
                loop_contraction=(-0.7 if ok else 0.4),
                verdict_code=(VERDICT_PASS if ok else VERDICT_DIVERGENT),
            )
            for ok in flags
        )
        return project_analogical_lexicon(
            glyphs,
            verdicts=verdicts,
            kula_circulation_ratio=kula_circulation_ratio,
            rupture_count=rupture_count,
            seed_digest=seed_digest,
        )

    @staticmethod
    def summarize(
        projection: LexiconProjection,
        *,
        prompt: str,
        arm: str,
        backend: str,
    ) -> dict[str, Any]:
        return {
            "arm": arm,
            "backend": backend,
            "bridge_kinds": sorted({b.bridge_kind for b in projection.bridges}),
            "glyph_nodes": sorted(g.canonical_name for g in projection.glyphs),
            "honest_pass_ratio": projection.honest_pass_ratio,
            "kula_circulation_ratio": projection.kula_circulation_ratio,
            "mean_solidity": projection.mean_solidity,
            "mirror_component_count": projection.mirror_curve.component_count,
            "mirror_monolinear": projection.mirror_curve.is_monolinear,
            "n_bridges": projection.n_bridges,
            "n_glyphs": projection.n_glyphs,
            "n_myths": projection.n_myths,
            "prompt": prompt,
        }

    def record(
        self,
        *,
        prompt: str,
        projection: LexiconProjection,
        arm: str = "default",
        backend: str = "deterministic",
    ) -> dict[str, Any]:
        record = self.summarize(projection, prompt=prompt, arm=arm, backend=backend)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
        return record

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
