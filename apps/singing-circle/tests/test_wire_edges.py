"""Strict wire edge cases beyond the happy path."""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import json
from singing_circle.world.wire import (
    ErrorCode,
    Glyph,
    Join,
    Note,
    WireError,
    decode_client_message,
)

def _decode(payload: object) -> object:
    return decode_client_message(json.dumps(payload))

class TestPortedWireEdgesPy(unittest.TestCase):
    def test_bytes_frames_decode(self) -> None:
        raw = json.dumps({"t": "join", "name": "Uma"}).encode("utf-8")
        assert decode_client_message(raw) == Join("Uma", None)

    def test_non_object_and_missing_type(self) -> None:
        with self.assertRaises(WireError) as non_object:
            _decode([1, 2, 3])
        assert non_object.exception.code is ErrorCode.MALFORMED
        with self.assertRaises(WireError) as missing:
            _decode({"name": "Uma"})
        assert missing.exception.code is ErrorCode.MALFORMED

    def test_join_name_and_token_limits(self) -> None:
        with self.assertRaises(WireError) as name:
            _decode({"t": "join", "name": "x" * 65})
        assert name.exception.code is ErrorCode.MALFORMED
        with self.assertRaises(WireError) as token:
            _decode({"t": "join", "name": "Uma", "seat_token": "x" * 257})
        assert token.exception.code is ErrorCode.MALFORMED
        with self.assertRaises(WireError) as empty:
            _decode({"t": "join", "name": ""})
        assert empty.exception.code is ErrorCode.MALFORMED

    def test_glyph_target_and_attached_limits(self) -> None:
        with self.assertRaises(WireError) as target:
            _decode({"t": "glyph", "intent": "offer_feast", "tones": [0], "target": "x" * 33})
        assert target.exception.code is ErrorCode.MALFORMED
        with self.assertRaises(WireError) as attached:
            _decode(
                {
                    "t": "glyph",
                    "intent": "gift_tablet",
                    "tones": [0],
                    "attached_tablet_hash": "x" * 65,
                }
            )
        assert attached.exception.code is ErrorCode.MALFORMED

    def test_glyph_missing_tones_is_refused(self) -> None:
        with self.assertRaises(WireError) as exc:
            _decode({"t": "glyph", "intent": "offer_feast"})
        assert exc.exception.code is ErrorCode.BAD_GLYPH

    def test_unknown_intent_is_kept_for_the_validator(self) -> None:
        message = _decode({"t": "glyph", "intent": "shout", "tones": [0, 1, 2, 3]})
        assert isinstance(message, Glyph)
        assert message.intent == "shout"

    def test_phase_zero_is_not_confused_with_missing(self) -> None:
        assert _decode({"t": "note", "stone": 0, "phase": 0}) == Note(0, 0)
        assert _decode({"t": "note", "stone": 0}) == Note(0, None)

    def test_bool_stone_and_float_phase_are_refused(self) -> None:
        with self.assertRaises(WireError):
            _decode({"t": "note", "stone": True})
        with self.assertRaises(WireError):
            _decode({"t": "note", "stone": 1, "phase": 1.5})


if __name__ == "__main__":
    unittest.main()
