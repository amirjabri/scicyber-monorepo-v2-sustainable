"""Chokwe lusona-inspired Eulerian mirror-curve topology (pure stdlib).

Tier 2 module: zero third-party imports, zero ``random``, zero salted Python
``hash()``.  Every deterministic tie-breaker uses ``glyphlang.canonical_sha256``.

Mathematical property:
    On an ``m x n`` dot lattice with reflecting outer walls and zero interior
    mirrors, a 45-degree ray tracing edge midpoints forms exactly ``gcd(m, n)``
    closed curves.  Coprime dimensions (e.g. 3x4 or 3x5) yield a single
    monolinear Eulerian curve (``component_count == 1``) symbolizing intact
    *Kula* 3-cycle circulation.  Deterministically inserting interior mirrors
    under low *Kula* or active ruptures splits the curve into multiple
    disconnected components (``component_count > 1``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from glyphlang import canonical_sha256


@dataclass(frozen=True, slots=True)
class MirrorCurveTopology:
    """One traced lattice weave (used as the Tier 2 visual unity operator)."""

    rows: int
    cols: int
    h_mirrors: tuple[tuple[int, int], ...]
    v_mirrors: tuple[tuple[int, int], ...]
    loops: tuple[tuple[tuple[float, float], ...], ...]
    component_count: int
    is_monolinear: bool


def trace_mirror_curves(
    rows: int,
    cols: int,
    h_mirrors: frozenset[tuple[int, int]] = frozenset(),
    v_mirrors: frozenset[tuple[int, int]] = frozenset(),
) -> MirrorCurveTopology:
    """Trace all closed 45-degree mirror curves on a ``rows x cols`` lattice.

    Conventions:
        - Directions: 0=NE, 1=SE, 2=SW, 3=NW
        - Cell edges: 0=North, 1=East, 2=South, 3=West
        - ``h_mirrors`` holds ``(r, c)`` horizontal walls between ``(r-1, c)`` and
          ``(r, c)`` for ``1 <= r < rows``, ``0 <= c < cols``.
        - ``v_mirrors`` holds ``(r, c)`` vertical walls between ``(r, c-1)`` and
          ``(r, c)`` for ``0 <= r < rows``, ``1 <= c < cols``.
    """
    if rows < 1 or cols < 1:
        raise ValueError(f"rows and cols must be >= 1, got ({rows}, {cols})")

    valid_h = frozenset(
        (r, c) for (r, c) in h_mirrors if 1 <= r < rows and 0 <= c < cols
    )
    valid_v = frozenset(
        (r, c) for (r, c) in v_mirrors if 0 <= r < rows and 1 <= c < cols
    )

    visited: set[tuple[int, int, int, int]] = set()
    raw_loops: list[tuple[tuple[float, float], ...]] = []

    def edge_pt(r: int, c: int, edge: int) -> tuple[float, float]:
        if edge == 0:
            dx, dy = 0.5, 0.0
        elif edge == 1:
            dx, dy = 1.0, 0.5
        elif edge == 2:
            dx, dy = 0.5, 1.0
        else:
            dx, dy = 0.0, 0.5
        return (round((c + dx) / cols, 6), round((r + dy) / rows, 6))

    # Map (entry_edge, travel_dir) -> exit_edge inside a unit cell
    inside_map = {
        (0, 1): 1, (0, 2): 3,  # from N going SE->E, SW->W
        (1, 2): 2, (1, 3): 0,  # from E going SW->S, NW->N
        (2, 3): 3, (2, 0): 1,  # from S going NW->W, NE->E
        (3, 0): 0, (3, 1): 2,  # from W going NE->N, SE->S
    }
    inward_dirs = {0: (1, 2), 1: (2, 3), 2: (3, 0), 3: (0, 1)}

    def cross_or_reflect(
        r: int, c: int, exit_e: int, d: int
    ) -> tuple[int, int, int, int]:
        if exit_e == 0:  # North edge
            if r == 0 or (r, c) in valid_h:
                return (r, c, 0, 1 if d == 0 else 2)
            return (r - 1, c, 2, d)
        if exit_e == 2:  # South edge
            if r == rows - 1 or (r + 1, c) in valid_h:
                return (r, c, 2, 0 if d == 1 else 3)
            return (r + 1, c, 0, d)
        if exit_e == 3:  # West edge
            if c == 0 or (r, c) in valid_v:
                return (r, c, 3, 1 if d == 2 else 0)
            return (r, c - 1, 1, d)
        # East edge
        if c == cols - 1 or (r, c + 1) in valid_v:
            return (r, c, 1, 3 if d == 0 else 2)
        return (r, c + 1, 3, d)

    for r in range(rows):
        for c in range(cols):
            for e in range(4):
                for d in inward_dirs[e]:
                    state = (r, c, e, d)
                    if state in visited:
                        continue
                    pts: list[tuple[float, float]] = []
                    cur = state
                    while cur not in visited:
                        visited.add(cur)
                        cr, cc, ce, cd = cur
                        pts.append(edge_pt(cr, cc, ce))
                        ex = inside_map[(ce, cd)]
                        cur = cross_or_reflect(cr, cc, ex, cd)
                    raw_loops.append(tuple(pts))

    # Each undirected closed curve is traced once in each direction; deduplicate canonically.
    unique_loops: list[tuple[tuple[float, float], ...]] = []
    seen_canonical: set[tuple[tuple[float, float], ...]] = set()
    for lp in raw_loops:
        canon_key = tuple(sorted(set(lp)))
        if canon_key not in seen_canonical:
            seen_canonical.add(canon_key)
            unique_loops.append(lp)

    return MirrorCurveTopology(
        rows=rows,
        cols=cols,
        h_mirrors=tuple(sorted(valid_h)),
        v_mirrors=tuple(sorted(valid_v)),
        loops=tuple(unique_loops),
        component_count=len(unique_loops),
        is_monolinear=(len(unique_loops) == 1),
    )


def kula_to_mirror_curve(
    kula_circulation_ratio: float,
    rupture_count: int,
    seed_digest: str,
    rows: int = 3,
    cols: int = 4,
) -> MirrorCurveTopology:
    """Map social circulation & ruptures onto a deterministic mirror-curve lattice.

    - Healthy circulation (``kula_circulation_ratio >= 0.55`` and ``rupture_count == 0``)
      on a coprime lattice (``gcd(rows, cols) == 1``) yields ``component_count == 1``.
    - Degraded *Kula* or active ruptures deterministically add interior mirrors
      selected via ``canonical_sha256`` until the weave splits
      (``component_count > 1``).
    """
    if math.gcd(rows, cols) != 1:
        raise ValueError(
            f"Default partnership lattice requires coprime dimensions, got ({rows}, {cols})"
        )

    kula_clean = (
        kula_circulation_ratio if math.isfinite(kula_circulation_ratio) else 0.0
    )
    kula_clean = max(0.0, min(1.0, kula_clean))
    ruptures = max(0, int(rupture_count))

    if kula_clean >= 0.55 and ruptures == 0:
        return trace_mirror_curves(rows, cols)

    # Candidate interior walls ordered deterministically via canonical_sha256.
    candidates: list[tuple[str, str, int, int]] = []
    for r in range(1, rows):
        for c in range(cols):
            key = canonical_sha256({"seed": seed_digest, "axis": "h", "r": r, "c": c})
            candidates.append((key, "h", r, c))
    for r in range(rows):
        for c in range(1, cols):
            key = canonical_sha256({"seed": seed_digest, "axis": "v", "r": r, "c": c})
            candidates.append((key, "v", r, c))
    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    # Target minimum component count rises with severity.
    severity = (
        ruptures + (1 if kula_clean < 0.55 else 0) + (1 if kula_clean < 0.30 else 0)
    )
    target_components = min(max(2, 1 + severity), rows * cols)

    h_set: set[tuple[int, int]] = set()
    v_set: set[tuple[int, int]] = set()
    best = trace_mirror_curves(rows, cols)

    # Greedily add deterministic walls that strictly increase loop fragmentation.
    for _, axis, r, c in candidates:
        next_h = frozenset(h_set | ({(r, c)} if axis == "h" else set()))
        next_v = frozenset(v_set | ({(r, c)} if axis == "v" else set()))
        trial = trace_mirror_curves(rows, cols, next_h, next_v)
        if trial.component_count > best.component_count:
            if axis == "h":
                h_set.add((r, c))
            else:
                v_set.add((r, c))
            best = trial
            if best.component_count >= target_components:
                break

    return best


__all__ = [
    "MirrorCurveTopology",
    "kula_to_mirror_curve",
    "trace_mirror_curves",
]
