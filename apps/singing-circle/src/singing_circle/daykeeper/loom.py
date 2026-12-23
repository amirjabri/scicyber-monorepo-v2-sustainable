"""The 16x16 polar loom: a Cartesian pixel grid with exact dihedral symmetry.

Geometry
--------
``grid[y][x]`` is a pixel for Canvas/RGB565, not a polar array. The value comes
from a continuous field sampled at pixel centres ``(u, v) = (x - 7.5, y - 7.5)``
with ``wedge = theta % (2*pi / fold)``, so the field itself is already
fold-periodic.

Why orbit filling
-----------------
A 16x16 lattice is closed under 90-degree rotation, but a sampled field is only
symmetric *up to floating point*: a value sitting on a quantisation boundary can
flip for a 1-ULP wedge difference. So symmetry is enforced structurally instead:
each pixel is filled with the value of a canonical representative of its orbit.
The result is exact by construction, and the group used is the honest one:

* ``fold == 2`` uses **D2** orbits (two reflections + 180 degrees). Fold 2 is not
  90-degree symmetric -- adding ``pi/2`` to theta changes ``theta mod pi`` -- and
  the tests assert that it does not claim to be.
* folds **4, 8 and 12** use **D4** orbits (90-degree rotation plus reflections),
  because ``pi/2`` is an exact multiple of ``2*pi/fold`` for each of them.

Determinism comes from SHA-256 over integer-encoded inputs, never from ``hash()``
(which is salted per process).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Sequence

LOOM_SIZE = 16
GRID = LOOM_SIZE - 1
HALF = (LOOM_SIZE - 1) / 2.0

#: Characters used by :func:`render_loom_ascii`, darkest first.
ASCII_RAMP = " .:-=+*#%@"


def select_loom_fold(novelty_n: float) -> int:
    """Choose the mandala fold for a given Concrescence score.

    Args:
        novelty_n: Empirical Concrescence ``N`` in [0, 1].

    Returns:
        ``2``, ``4``, ``8`` or ``12`` per the design thresholds
        (``<0.40 -> 2``, ``<0.70 -> 4``, ``<0.85 -> 8``, otherwise ``12``).
    """
    n = float(novelty_n)
    if n < 0.40:
        return 2
    if n < 0.70:
        return 4
    if n < 0.85:
        return 8
    return 12


def _orbit_d2(x: int, y: int) -> list[tuple[int, int]]:
    """The D2 orbit of a pixel: identity, 180 degrees, and both reflections."""
    return [(x, y), (GRID - x, GRID - y), (x, GRID - y), (GRID - x, y)]


def _orbit_d4(x: int, y: int) -> list[tuple[int, int]]:
    """The D4 orbit of a pixel: four rotations and four reflections."""
    return [
        (x, y),
        (GRID - y, x),
        (GRID - x, GRID - y),
        (y, GRID - x),
        (x, GRID - y),
        (GRID - x, y),
        (y, x),
        (GRID - y, GRID - x),
    ]


def _digest(loom_seed: Sequence[int], fold: int, x: int, y: int,
            velocity_step: int, d_eff_step: int) -> float:
    """Deterministic pseudo-noise in [0, 1) for one cell."""
    raw = (
        f"|{int(loom_seed[0])},{int(loom_seed[1])},{int(loom_seed[2])}"
        f"|{int(fold)}|{int(x)}|{int(y)}|{int(velocity_step)}|{int(d_eff_step)}"
    )
    digest = hashlib.sha256(raw.encode("ascii")).digest()
    return int.from_bytes(digest[:4], "big") / 0xFFFFFFFF


def _cell(x: int, y: int, fold: int, seed: Sequence[int],
          velocity_step: int, d_eff_step: int) -> int:
    """Sample the continuous polar-folded field at one pixel centre."""
    u = x - HALF
    v = y - HALF
    radius = math.hypot(u, v) / (HALF * math.sqrt(2.0))
    theta = math.atan2(v, u)
    # The fold lives here: the wedge is the only angular input to the shape.
    wedge = theta % (2.0 * math.pi / fold)
    spoke = 0.5 + 0.5 * math.cos(fold * theta)
    wedge_profile = 0.5 + 0.5 * math.cos(wedge * fold)
    ring = 0.5 + 0.5 * math.cos(radius * math.pi * 3.0)
    noise = _digest(seed, fold, x, y, velocity_step, d_eff_step)
    value = (
        0.34 * ring
        + 0.30 * spoke
        + 0.12 * wedge_profile
        + 0.14 * (1.0 - radius)
        + 0.10 * noise
    )
    return max(0, min(255, round(value * 255.0)))


def generate_16x16_loom(
    loom_seed: Sequence[int],
    novelty_n: float,
    velocity_dn: float = 0.0,
    d_eff: float = 2.0,
) -> tuple[int, list[list[int]]]:
    """Generate the mandala for one table.

    Args:
        loom_seed: Three seed bytes from the enclosing tablet or beacon.
        novelty_n: Concrescence ``N``; decides the fold and nothing else.
        velocity_dn: Ingression velocity; perturbs the pattern.
        d_eff: Participation ratio; perturbs the pattern.

    Returns:
        ``(fold, grid)`` where ``grid[y][x]`` is an int in ``[0, 255]`` and the
        grid carries the exact dihedral symmetry of its fold (D2 for 2, D4 for
        4/8/12). Deterministic for identical arguments, in any process.
    """
    fold = select_loom_fold(novelty_n)
    velocity_step = round(float(velocity_dn) * 1000.0)
    d_eff_step = round(float(d_eff) * 1000.0)
    orbits = _orbit_d2 if fold == 2 else _orbit_d4

    grid: list[list[int]] = [[0] * LOOM_SIZE for _ in range(LOOM_SIZE)]
    filled = [[False] * LOOM_SIZE for _ in range(LOOM_SIZE)]
    for y in range(LOOM_SIZE):
        for x in range(LOOM_SIZE):
            if filled[y][x]:
                continue
            orbit = [(px, py) for px, py in orbits(x, y)
                     if 0 <= px < LOOM_SIZE and 0 <= py < LOOM_SIZE]
            rep_x, rep_y = min(orbit, key=lambda p: (p[1], p[0]))
            value = _cell(rep_x, rep_y, fold, loom_seed, velocity_step, d_eff_step)
            for px, py in orbit:
                grid[py][px] = value
                filled[py][px] = True
    return fold, grid


def render_loom_ascii(grid: Iterable[Iterable[int]]) -> str:
    """Render a loom as square ASCII art (one character per pixel)."""
    top = len(ASCII_RAMP) - 1
    lines = []
    for row in grid:
        line = "".join(ASCII_RAMP[min(top, int(v) * len(ASCII_RAMP) // 256)] for v in row)
        lines.append(line)
    return "\n".join(lines)


__all__ = [
    "ASCII_RAMP",
    "LOOM_SIZE",
    "generate_16x16_loom",
    "render_loom_ascii",
    "select_loom_fold",
]
