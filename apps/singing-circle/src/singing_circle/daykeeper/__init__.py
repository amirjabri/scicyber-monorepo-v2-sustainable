"""glyphlang (Tier 0) — frozen contracts, the polar loom, invariants, protocol.

This package is **standard library only**. Import order matters to nobody: there
is no third-party import anywhere in it, and ``tests/unit/test_scaffold.py``
enforces that in a fresh interpreter.

Public surface:

* :mod:`glyphlang.contracts` — ``SCHEMA_VERSION``, ``BiomeSnapshot``, the 32-byte
  ``MeshBeacon`` and its CRC.
* :mod:`glyphlang.loom` — ``select_loom_fold`` and ``generate_16x16_loom``.
* :mod:`glyphlang.protocol` — intents, utterances, and sealed clay tablets.
"""

from __future__ import annotations

from .contracts import (
    BEACON_FMT,
    BEACON_MAGIC,
    BEACON_SIZE,
    SCHEMA_VERSION,
    BiomeSnapshot,
    MeshBeacon,
    crc16_ccitt,
)
from .loom import (
    LOOM_SIZE,
    generate_16x16_loom,
    render_loom_ascii,
    select_loom_fold,
)
from .protocol import (
    KILN_MIN_D_EFF,
    KILN_MIN_FOLD,
    ClayTablet,
    GlyphUtterance,
    IntentGlyph,
    canonical_json_bytes,
    canonical_sha256,
    fire_clay_tablet,
    validate_utterance,
    verify_and_render_tablet,
)

__version__ = "0.2.0"

__all__ = [
    "BEACON_FMT",
    "BEACON_MAGIC",
    "BEACON_SIZE",
    "KILN_MIN_D_EFF",
    "KILN_MIN_FOLD",
    "LOOM_SIZE",
    "SCHEMA_VERSION",
    "BiomeSnapshot",
    "ClayTablet",
    "GlyphUtterance",
    "IntentGlyph",
    "MeshBeacon",
    "__version__",
    "canonical_json_bytes",
    "canonical_sha256",
    "crc16_ccitt",
    "fire_clay_tablet",
    "generate_16x16_loom",
    "render_loom_ascii",
    "select_loom_fold",
    "validate_utterance",
    "verify_and_render_tablet",
]
