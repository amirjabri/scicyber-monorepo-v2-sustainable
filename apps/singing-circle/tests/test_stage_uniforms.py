"""M5.6 uniform packing: 112-byte std140, ROM textures and FFT fallback."""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import struct
import time
from singing_circle.stage.audio_fft import AudioFFT
from singing_circle.stage.net import RoomView
from singing_circle.stage.uniforms import (
    ANCESTOR_SIZE,
    SCORE_ROWS,
    SEAT_ROWS,
    STAGE_UNIFORM_BYTES,
    TRUST_SIZE,
    StagePacker,
    StageUniforms,
    fold_for,
    regime_id,
)

def _unpack(data: bytes, count: int) -> tuple[float, ...]:
    return struct.unpack(f"<{count}f", data)

def _view(**over: object) -> RoomView:
    base: dict[str, object] = {
        "connected": True,
        "room_id": "night",
        "day": 360,
        "beat": 5,
        "window": 22,
        "wayeb": True,
        "regime": "optimal",
        "alpha": 0.93,
        "d_eff": 3.9,
        "bloom": 0.82,
        "harmony": 0.44,
        "clash": 0.21,
        "covenants": 2,
        "velocity": 0.03,
        "fracture": True,
        "phase_coherence": 0.81,
        "biomes": (
            ("river_clay", 0.72, 0.61),
            ("brine_flats", 0.44, 0.18),
            ("oak_ridge", 0.66, 0.31),
        ),
        "seats": (
            (0, True, 4),
            (1, True, 2),
            (2, False, 0),
            (3, False, 0),
            (4, False, 0),
            (5, False, 0),
            (6, False, 3),
        ),
        "score": ((0, 0, 0), (0, 4, 2), (1, 8, 4), (6, 2, 1), (6, 10, 3)),
        "edges": ((0, 1, 0.7), (1, 2, 0.55)),
        "weakest_cut": (0, 2, 0.55),
        "ancestor": tuple(tuple((row + col) % 5 for col in range(16)) for row in range(16)),
        "tablet_hash": "abc",
        "covenant_at": time.monotonic(),
        "trickster_at": time.monotonic(),
    }
    base.update(over)
    return RoomView(**base)  # type: ignore[arg-type]

class TestPortedStageUniformsPy(unittest.TestCase):
    def test_stage_uniforms_are_exactly_112_bytes(self) -> None:
        uniforms = StageUniforms(
            (1.0, 0.016, 1920.0, 1080.0),
            (0.9, 3.8, 8.0, 2.0),
            (0.2, 0.4, 2.0, 1.0),
            (5.0, 0.1, 0.03, 1.0),
            (0.1, 0.2, 0.3, 0.4),
            (0.7, 0.4, 0.6, 0.57),
            (0.8, 0.9, 1.0, 0.67),
        )
        data = uniforms.pack()
        assert len(data) == STAGE_UNIFORM_BYTES == 112
        values = _unpack(data, 28)
        assert values[:4] == approx((1.0, 0.016, 1920.0, 1080.0))
        assert values[-4:] == approx((0.8, 0.9, 1.0, 0.67))

    def test_fold_and_regime_mapping(self) -> None:
        assert [fold_for(value) for value in (0.1, 0.4, 0.7, 0.85)] == [2, 4, 8, 12]
        assert [regime_id(name) for name in ("habit", "metastable", "optimal", "turbulence")] == [0, 1, 2, 3]
        assert regime_id("nonsense") == 1

    def test_packer_fills_every_plane(self) -> None:
        view = _view()
        packed = StagePacker().pack(
            view,
            (0.11, 0.22, 0.33, 0.44),
            time_s=12.5,
            dt=0.016,
            width=2560,
            height=1440,
            render_scale=0.67,
            zoom_phase=0.25,
            beat_phase=5.5,
        )
        u = _unpack(packed.uniforms, 28)
        assert u[0:4] == approx((12.5, 0.016, 2560.0, 1440.0))
        assert u[4] == approx(0.93) and u[5] == approx(3.9)
        assert u[6] == 8.0 and u[7] == 2.0
        assert u[8] == approx(0.21) and u[9] == approx(0.44)
        assert u[10] == 2.0 and u[11] == 1.0
        assert u[12] == 5.5 and u[13] == 0.25
        assert u[14] == approx(0.03) and u[15] == 1.0
        assert u[16:20] == approx((0.11, 0.22, 0.33, 0.44))
        assert u[20] == approx(0.72) and u[21] == approx(0.44)
        assert u[22] == approx(0.66)
        assert u[23] == approx(2 / 7)
        assert u[24] > 0.9 and u[25] > 0.9 and u[26] == 1.0
        assert u[27] == approx(0.67)

        assert len(packed.score_steps) == SCORE_ROWS * 16
        first = _unpack(packed.score_steps[:16], 4)
        assert first == (0.0, 0.0, 0.0, 1.0)
        assert len(packed.trust_mat) == TRUST_SIZE * 4
        trust = _unpack(packed.trust_mat, TRUST_SIZE)
        assert trust[0 * 7 + 1] == approx(0.7)
        assert trust[1 * 7 + 0] == approx(0.7)
        assert trust[0 * 7 + 0] == 0.0
        assert len(packed.seats_buf) == SEAT_ROWS * 16
        seats = _unpack(packed.seats_buf, 32)
        assert seats[0] == 1.0 and seats[1] == 0.0 and seats[2] == 4.0
        assert seats[7 * 4 : 7 * 4 + 4] == approx((0.0, 2.0, 0.55, 1.0))
        assert len(packed.ancestor_tex) == ANCESTOR_SIZE * ANCESTOR_SIZE
        assert packed.has_ancestor is True

    def test_ancestor_null_is_a_zero_rom(self) -> None:
        packed = StagePacker().pack(
            _view(ancestor=None),
            (0.0, 0.0, 0.0, 0.0),
            time_s=0.0,
            dt=0.0,
            width=64,
            height=64,
        )
        assert packed.has_ancestor is False
        assert packed.ancestor_tex == bytes(256)
        assert _unpack(packed.uniforms, 28)[15] == 0.0

    def test_ancestor_grid_is_uploaded_verbatim(self) -> None:
        grid = tuple(tuple(255 if col == 1 else col for col in range(16)) for row in range(16))
        packed = StagePacker().pack(
            _view(ancestor=grid),
            (0.0, 0.0, 0.0, 0.0),
            time_s=0.0,
            dt=0.0,
            width=64,
            height=64,
        )
        assert packed.ancestor_tex[0] == 0 and packed.ancestor_tex[1] == 255
        assert packed.ancestor_tex[16] == 0
        assert packed.ancestor_tex == bytes(value for row in grid for value in row)

    def test_seat_six_auto_trickster_sets_the_purple_flash(self) -> None:
        packed = StagePacker().pack(
            _view(trickster_at=time.monotonic(), score=((6, 2, 1), (6, 10, 3))),
            (0.0, 0.0, 0.0, 0.0),
            time_s=0.0,
            dt=0.0,
            width=64,
            height=64,
        )
        u = _unpack(packed.uniforms, 28)
        assert u[24] > 0.9
        seats = _unpack(packed.seats_buf, 32)
        assert seats[6 * 4 + 3] == 1.0

    def test_audio_fft_fallback_is_deterministic(self) -> None:
        monkeypatch = None
        fft = AudioFFT(device="none")
        assert fft.start() is False
        first = fft.levels(4.0, 1.0)
        second = fft.levels(4.0, 1.0)
        assert first == second
        assert all(0.0 <= value <= 1.0 for value in first)
        other = fft.levels(4.0, 9.0)
        assert other == first
        assert fft.levels(0.0, 0.0) != first
        fft.close()


if __name__ == "__main__":
    unittest.main()
