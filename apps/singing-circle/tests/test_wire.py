"""Strict JSON wire decoding and the outbound builders."""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import json
from singing_circle.world.wire import (
    ErrorCode,
    Glyph,
    Join,
    Leave,
    Note,
    Ping,
    Reset,
    Stage,
    WireError,
    bye,
    canonical_intent,
    decode_client_message,
    draft_event,
    error,
    glyph_event,
    note_event,
    pong,
    reject,
    welcome,
)

def _decode(payload: object) -> object:
    return decode_client_message(json.dumps(payload))

class TestPortedWirePy(unittest.TestCase):
    def test_join_round_trip_and_defaults(self) -> None:
        assert _decode({"t": "join", "name": "Uma"}) == Join("Uma", None)
        assert _decode({"t": "join", "name": "Uma", "seat_token": "abc", "v": 1}) == Join(
            "Uma", "abc"
        )

    def test_note_defaults_and_phase(self) -> None:
        assert _decode({"t": "note", "stone": 3}) == Note(3, None)
        assert _decode({"t": "note", "stone": 3, "phase": 7}) == Note(3, 7)

    def test_glyph_alias_is_canonicalised(self) -> None:
        message = _decode(
            {
                "t": "glyph",
                "intent": "seal_covenant",
                "tones": [0, 2, 4, 1],
                "target": "brine_flats",
                "attached_tablet_hash": None,
            }
        )
        assert isinstance(message, Glyph)
        assert message.intent == "propose_covenant"
        assert canonical_intent("seal_covenant") == "propose_covenant"
        assert canonical_intent("offer_feast") == "offer_feast"

    def test_control_frames(self) -> None:
        for payload, expected in [
        ({"t": "leave"}, Leave()),
        ({"t": "ping"}, Ping()),
        ({"t": "reset"}, Reset()),
    ]:
            with self.subTest(payload=payload, expected=expected):
                assert _decode(payload) == expected

    def test_bad_frames_raise_named_codes(self) -> None:
        with self.assertRaises(WireError) as malformed:
            decode_client_message("not json")
        assert malformed.exception.code is ErrorCode.MALFORMED
        with self.assertRaises(WireError) as unknown:
            _decode({"t": "shout"})
        assert unknown.exception.code is ErrorCode.UNKNOWN_TYPE
        with self.assertRaises(WireError) as stone:
            _decode({"t": "note", "stone": 9})
        assert stone.exception.code is ErrorCode.BAD_NOTE
        with self.assertRaises(WireError) as phase:
            _decode({"t": "note", "stone": 1, "phase": 16})
        assert phase.exception.code is ErrorCode.BAD_NOTE
        with self.assertRaises(WireError) as tone:
            _decode({"t": "glyph", "intent": "offer_feast", "tones": [True, 1, 2, 3]})
        assert tone.exception.code is ErrorCode.BAD_GLYPH
        with self.assertRaises(WireError) as too_few:
            _decode({"t": "glyph", "intent": "offer_feast", "tones": [0, 1, 2]})
        assert too_few.exception.code is ErrorCode.BAD_GLYPH
        with self.assertRaises(WireError) as out_of_range:
            _decode({"t": "glyph", "intent": "offer_feast", "tones": [0, 1, 2, 9]})
        assert out_of_range.exception.code is ErrorCode.BAD_GLYPH
        with self.assertRaises(WireError) as version:
            _decode({"t": "join", "name": "Uma", "v": 2})
        assert version.exception.code is ErrorCode.BAD_JOIN

    def test_oversize_frame_is_refused(self) -> None:
        with self.assertRaises(WireError) as exc:
            decode_client_message("x" * 4096, max_bytes=64)
        assert exc.exception.code is ErrorCode.TOO_LARGE

    def test_outbound_builders_are_json_safe(self) -> None:
        frames = [
            welcome("r1", 0, "tok", "Uma", "river_clay", "valley"),
            note_event(0, 2, 5, 1, False),
            glyph_event(0, "offer_feast", "brine_flats", (0, 2, 4, 1), ("feast",)),
            reject("honesty", "GL-HONEST-06", intent="offer_feast"),
            error("room_full", "full"),
            bye("replaced"),
            pong(),
        ]
        encoded = json.dumps(frames)
        assert json.loads(encoded) == frames

    def test_stage_canonicalises_and_allows_empty_or_eight_steps(self) -> None:
        assert _decode({"t": "stage", "steps": [], "glyph": None}) == Stage((), None)
        message = _decode(
            {"t": "stage", "steps": [[4, 1], [0, 3]], "glyph": "seal_covenant"}
        )
        assert message == Stage(((0, 3), (4, 1)), "propose_covenant")
        eight = _decode(
            {"t": "stage", "steps": [[i, i % 5] for i in range(8)], "glyph": None}
        )
        assert isinstance(eight, Stage) and len(eight.steps) == 8

    def test_stage_rejects_malformed_or_duplicate_steps(self) -> None:
        for payload in [
        {"t": "stage", "steps": None},
        {"t": "stage", "steps": [[0, 0]] * 9},
        {"t": "stage", "steps": [[0]]},
        {"t": "stage", "steps": [[0, 0, 0]]},
        {"t": "stage", "steps": [[True, 0]]},
        {"t": "stage", "steps": [[0, False]]},
        {"t": "stage", "steps": [[16, 0]]},
        {"t": "stage", "steps": [[0, 5]]},
        {"t": "stage", "steps": [[0, 0], [0, 1]]},
    ]:
            with self.subTest(payload=payload):
                with self.assertRaises(WireError) as exc:
                    _decode(payload)
                assert exc.exception.code is ErrorCode.BAD_STAGE

    def test_draft_builder_keeps_null_stones_for_rhythm_only(self) -> None:
        full = draft_event(0, 7, "full", [(0, 2)], "offer_feast")
        rhythm = draft_event(0, 7, "rhythm", [(0, None)], None)
        hidden = draft_event(0, 7, "hidden", [], None)
        assert full["steps"] == [[0, 2]] and full["glyph"] == "offer_feast"
        assert rhythm["steps"] == [[0, None]] and rhythm["glyph"] is None
        assert hidden["steps"] == [] and hidden["visibility"] == "hidden"
        json.dumps([full, rhythm, hidden])

    def test_join_observer_defaults_to_false(self) -> None:
        assert _decode({"t": "join", "name": "Hearth"}) == Join("Hearth", None, False)
        assert _decode(
            {"t": "join", "name": "Hearth", "seat_token": "abc", "observer": False}
        ) == Join("Hearth", "abc", False)

    def test_join_observer_true_is_preserved(self) -> None:
        assert _decode({"t": "join", "name": "Hearth", "observer": True}) == Join(
            "Hearth", None, True
        )

    def test_join_observer_must_be_a_boolean(self) -> None:
        for value in ["true", 1, 0, [], {}]:
            with self.subTest(value=value):
                with self.assertRaises(WireError) as exc:
                    _decode({"t": "join", "name": "Hearth", "observer": value})
                assert exc.exception.code is ErrorCode.MALFORMED
                assert "observer" in exc.exception.reason

    def test_welcome_observer_shape_is_explicit(self) -> None:
        observer = welcome(
            "night", None, None, "Hearth", "", "observer", observer=True
        )
        assert observer["seat"] is None
        assert observer["seat_token"] is None
        assert observer["observer"] is True
        player = welcome("night", 0, "tok", "Uma", "river_clay", "valley")
        assert player["observer"] is False
        assert player["seat"] == 0 and player["seat_token"] == "tok"
        assert "observer_readonly" in {code.value for code in ErrorCode}


if __name__ == "__main__":
    unittest.main()
