"""Frozen Tier-0 contracts: the schema string and the 32-byte hardware beacon."""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import dataclasses
import struct
from singing_circle.daykeeper.contracts import (
    BEACON_FMT,
    SCHEMA_VERSION,
    BiomeSnapshot,
    MeshBeacon,
    crc16_ccitt,
)

def _beacon() -> MeshBeacon:
    return MeshBeacon(
        day=137,
        biome=1,
        is_wayeb=False,
        novelty_n=0.72,
        pillars=(0.61, 0.55, 0.49, 0.66),
        loom_seed=(7, 11, 13),
        velocity_dn=0.021,
        d_eff=2.83,
        fiedler=0.41,
        phi=0.12,
        covenant_mask=0x0003,
        motif=(0, 2, 4),
        node_id="rc-01a",
    )

class TestPortedContractsPy(unittest.TestCase):
    def test_schema_version_is_the_frozen_string(self) -> None:
        assert SCHEMA_VERSION == "1.0"

    def test_beacon_layout_is_exactly_32_bytes(self) -> None:
        assert struct.calcsize(BEACON_FMT) == 32

    def test_crc16_ccitt_matches_the_standard_check_value(self) -> None:
        assert crc16_ccitt(b"123456789") == 0x29B1

    def test_beacon_round_trips_through_32_bytes(self) -> None:
        """The contract is the byte stream; floats come back within one quantum."""
        beacon = _beacon()
        blob = beacon.pack()
        assert len(blob) == 32
        again = MeshBeacon.unpack(blob)
        assert again.pack() == blob
        quantum = 1.0 / 255.0
        assert abs(again.novelty_n - beacon.novelty_n) <= quantum
        assert abs(again.fiedler - beacon.fiedler) <= quantum
        assert abs(again.d_eff - beacon.d_eff) <= MeshBeacon.D_EFF_SPAN * quantum
        assert again.loom_seed == beacon.loom_seed
        assert again.node_id.strip() == beacon.node_id.strip()
        assert again.is_wayeb == beacon.is_wayeb
        assert again.motif == beacon.motif

    def test_beacon_rejects_a_corrupted_payload(self) -> None:
        blob = bytearray(_beacon().pack())
        blob[9] ^= 0xFF
        with self.assertRaisesRegex(ValueError, "crc"):
            MeshBeacon.unpack(bytes(blob))

    def test_beacon_rejects_a_foreign_magic(self) -> None:
        blob = bytearray(_beacon().pack())
        blob[0:4] = b"XXXX"
        with self.assertRaisesRegex(ValueError, "magic"):
            MeshBeacon.unpack(bytes(blob))

    def test_beacon_quantises_and_clamps_out_of_range_input(self) -> None:
        wild = dataclasses.replace(_beacon(), novelty_n=5.0, d_eff=-3.0, fiedler=9.9)
        round_tripped = MeshBeacon.unpack(wild.pack())
        assert 0.0 <= round_tripped.novelty_n <= 1.0
        assert 0.0 <= round_tripped.fiedler <= 1.0

    def test_snapshot_is_frozen_and_carries_the_schema_version(self) -> None:
        snap = BiomeSnapshot(
            biome_name="river_clay", day_index=3, surplus_food=0.4, is_wayeb=False,
            tzolkin_label="4 Ahau", agent_names=("Ix", "Kal", "Nim"),
        )
        assert snap.schema_version == SCHEMA_VERSION
        with self.assertRaises(dataclasses.FrozenInstanceError):
            snap.surplus_food = 0.9  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
