"""Port invariants: golden web bytes, wire version, UBO layout and seat_0 convention."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import unittest

from glyphlang import canonical_json, canonical_sha256
from shamanic_engine import ENVIRONMENT_SEAT, PHASE_PRIORITY
from shamanic_engine import RitualPhase as Tier2RitualPhase
from singing_circle._engine.tribe import RitualPhase as EngineRitualPhase
from singing_circle.daykeeper import canonical_json_bytes
from singing_circle.daykeeper import canonical_sha256 as v1_canonical_sha256
from singing_circle.stage.lexicon_uniforms import (
    BRIDGES_OFFSET,
    GLOBALS_BYTES,
    GLYPHS_OFFSET,
    MYTHS_OFFSET,
    UBO_TOTAL_BYTES,
)
from singing_circle.stage.uniforms import (
    ANCESTOR_SIZE,
    SCORE_ROWS,
    SEAT_COUNT,
    STAGE_UNIFORM_BYTES,
    TRUST_SIZE,
)
from singing_circle.world.rooms import SEAT_COUNT as ROOM_SEAT_COUNT
from singing_circle.world.rooms import SEAT_LAYOUT
from singing_circle.world.session import SEAT_NAMES
from singing_circle.world.wire import WIRE_VERSION

APP = pathlib.Path(__file__).resolve().parents[1]

#: SHA-256 of the V1 ``apps/daykeeper-world/web`` assets (byte-parity pin).
WEB_SHA256 = {
    "index.html": "21e23b43cc37575bb9c5b6c73418fe91a1973d258d717b590632a4fceb2cc44b",
    "manifest.json": "8115b37fc57334de35f0a5c2dbebf2127a25e0789593ee187be2930870e792fd",
    "icon.svg": "4cf042ad3a64e547092331a52038658117c7caa78d76e38426395b68c7fd897f",
}


class TestPortInvariants(unittest.TestCase):
    def test_web_assets_are_byte_identical_to_v1(self) -> None:
        for name, expected in WEB_SHA256.items():
            data = (APP / "web" / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected, name)

    def test_wire_version_is_one_everywhere(self) -> None:
        self.assertEqual(WIRE_VERSION, 1)
        text = (APP / "web" / "index.html").read_text(encoding="utf-8")
        block = re.search(
            r'<script type="application/json" id="protocol">(.*?)</script>', text, re.S
        )
        assert block is not None
        protocol = json.loads(block.group(1))
        self.assertEqual(protocol["wire_version"], 1)
        self.assertEqual(
            protocol["client_frames"],
            ["join", "note", "glyph", "stage", "leave", "ping", "reset"],
        )
        self.assertEqual(protocol["heartbeat_hz"], [82, 38])
        self.assertEqual(protocol["pentatonic_midi"], [62, 64, 67, 69, 71])

    def test_stage_uniform_layout_is_unchanged(self) -> None:
        self.assertEqual(STAGE_UNIFORM_BYTES, 112)
        self.assertEqual(SCORE_ROWS, 56)
        self.assertEqual(TRUST_SIZE, 49)
        self.assertEqual(SEAT_COUNT, 7)
        self.assertEqual(ANCESTOR_SIZE, 16)

    def test_lexicon_ubo_is_exactly_2880_bytes(self) -> None:
        self.assertEqual(UBO_TOTAL_BYTES, 2880)
        self.assertEqual(GLOBALS_BYTES, 64)
        self.assertEqual(GLYPHS_OFFSET, 64)
        self.assertEqual(BRIDGES_OFFSET, 64 + 16 * 48)
        self.assertEqual(MYTHS_OFFSET, 64 + 16 * 48 + 32 * 48)
        self.assertEqual(MYTHS_OFFSET + 8 * 64, 2880)

    def test_seat_zero_is_playable_valley_in_world_rooms(self) -> None:
        # apps/singing-circle world convention: seat_0 is the first playable
        # valley seat, seat 6 is the (playable/auto) trickster.
        self.assertEqual(ROOM_SEAT_COUNT, 7)
        self.assertEqual(SEAT_LAYOUT[0], ("river_clay", "valley"))
        self.assertEqual(SEAT_LAYOUT[6], ("oak_ridge", "trickster"))
        self.assertEqual(SEAT_NAMES, tuple(f"seat_{i}" for i in range(7)))
        # the ceremony-contract convention (Tier 2) is documented separately
        self.assertEqual(ENVIRONMENT_SEAT, 0)

    def test_engine_and_tier2_share_one_ritual_phase_enum(self) -> None:
        self.assertIs(EngineRitualPhase, Tier2RitualPhase)
        self.assertEqual(
            tuple(phase.value for phase in PHASE_PRIORITY),
            (
                "return_cadence",
                "ember_stillness",
                "unmaking",
                "liminal_swap",
                "driving",
                "emergence",
            ),
        )

    def test_daykeeper_canonical_json_bytes_keeps_v1_long_float_digits(self) -> None:
        # glass_box trace digests depend on the exact V1 serializer; Tier 0
        # canonical_json rounds floats to 12 dp, so the app keeps the V1 helper.
        payload = {"ftle": -0.004922567272236336, "b_param": 0.2}
        raw = canonical_json_bytes(payload)
        self.assertEqual(raw, b'{"b_param":0.2,"ftle":-0.004922567272236336}')
        self.assertNotEqual(raw, canonical_json(payload).encode("utf-8"))
        # pre-rounded clay-tablet payloads agree between the two serializers
        tablet_payload = {"d_eff": 2.83, "novelty_n": 0.72, "schema_version": "1.0"}
        self.assertEqual(
            canonical_json_bytes(tablet_payload),
            canonical_json(tablet_payload).encode("utf-8"),
        )
        self.assertEqual(
            canonical_sha256(tablet_payload), v1_canonical_sha256(tablet_payload)
        )


if __name__ == "__main__":
    unittest.main()
