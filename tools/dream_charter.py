"""Phase 5: Shamanic Charter allowlist guard for dream-cycle candidate diffs.

The dream cycle may ONLY mutate the declared ritual surface
(``cartridges/active_manifest.json`` and its SIM archive).  Anything under
``core/``, the AST linter, the deterministic safety maths (``dt_cbf.py``,
``substrate_dynamics.py``), the frozen held-out suite (``evals/d_out/``) or
``AGENTS.md`` / ``.clinerules`` is hard-rejected.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

FROZEN_PREFIXES: tuple[str, ...] = ("core/", "evals/d_out/")
FROZEN_FILES: frozenset[str] = frozenset(
    {"tools/ast_lint.py", "AGENTS.md", ".clinerules"}
)
FROZEN_BASENAMES: frozenset[str] = frozenset(
    {"dt_cbf.py", "substrate_dynamics.py"}
)
#: Everything the dream cycle is allowed to touch.
ALLOWED_MUTABLE_PREFIXES: tuple[str, ...] = (
    "cartridges/",
    "sweeps/sim_archive/",
)


class CharterViolation(ValueError):
    """Raised when a candidate dream diff touches a frozen / non-mutable path."""


def _normalize(raw: str) -> str:
    path = str(raw).strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def _is_frozen(path: str) -> str | None:
    for prefix in FROZEN_PREFIXES:
        if path == prefix.rstrip("/") or path.startswith(prefix):
            return f"frozen prefix {prefix!r}"
    if path in FROZEN_FILES:
        return "frozen file"
    if Path(path).name in FROZEN_BASENAMES:
        return f"frozen safety module {Path(path).name!r}"
    return None


def validate_dream_diff(changed_paths: Sequence[str]) -> tuple[str, ...]:
    """Return normalized changed paths; raise ``CharterViolation`` if any is frozen.

    Rules (strict allowlist):
      1. any path under a frozen prefix / file / safety module is rejected;
      2. any path outside the mutable ritual surface is rejected.
    """
    normalized: list[str] = []
    for raw in changed_paths:
        path = _normalize(raw)
        if not path:
            continue
        frozen = _is_frozen(path)
        if frozen is not None:
            raise CharterViolation(f"rejected {path!r}: {frozen}")
        if not any(path.startswith(prefix) for prefix in ALLOWED_MUTABLE_PREFIXES):
            raise CharterViolation(
                f"rejected {path!r}: outside the mutable ritual surface "
                f"{ALLOWED_MUTABLE_PREFIXES}"
            )
        normalized.append(path)
    return tuple(normalized)


__all__ = [
    "ALLOWED_MUTABLE_PREFIXES",
    "CharterViolation",
    "FROZEN_BASENAMES",
    "FROZEN_FILES",
    "FROZEN_PREFIXES",
    "validate_dream_diff",
]
