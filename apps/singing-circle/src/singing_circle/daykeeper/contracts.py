"""Frozen Tier-0 contracts. Standard library only.

Two things live here and neither may drift without bumping ``SCHEMA_VERSION``:

* :class:`BiomeSnapshot` — the read-only view of a biome that every higher tier
  exchanges (Tier 2 produces it, Tier 1 scores it, Tier 3 ships it).
* :class:`MeshBeacon` — the 32-byte big-endian LoRa frame defined by
  ``BEACON_FMT``. The layout is a *wire* contract, so the invariant is byte
  equality: ``unpack(pack(x)).pack() == pack(x)``.

Quantisation is explicit and lossy on purpose. A beacon carries one byte for a
normalised float; the helpers below state the scaling rather than hiding it, and
out-of-range input is clamped instead of producing a byte that wraps.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import ClassVar

#: Frozen protocol version. A string: the store schema uses an int for its own
#: envelope, and conflating the two was the first bug this file prevented.
SCHEMA_VERSION = "1.0"

#: Magic that opens every beacon.
BEACON_MAGIC = b"SCYC"

#: 4s magic, H day, B biome|wayeb, B novelty, 4B pillars, 3B loom seed,
#: b velocity, 3B (d_eff, fiedler, phi), H covenant mask, 3s motif,
#: 6s node id, H crc16. Big-endian, no padding: exactly 32 bytes.
BEACON_FMT = "!4sHBB4B3Bb3BH3s6sH"

BEACON_SIZE = 32


def crc16_ccitt(data: bytes) -> int:
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, no reflection).

    Args:
        data: bytes to checksum.

    Returns:
        The 16-bit checksum. ``crc16_ccitt(b"123456789") == 0x29B1``.
    """
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def _unit_to_byte(value: float) -> int:
    """Quantise a value in [0, 1] to one byte, clamping outside it."""
    return max(0, min(255, round(float(value) * 255.0)))


def _byte_to_unit(raw: int) -> float:
    return raw / 255.0


def _scaled_to_byte(value: float, span: float) -> int:
    """Quantise ``value`` in [0, span] to one byte."""
    if span <= 0:
        raise ValueError("span must be positive")
    return max(0, min(255, round(float(value) / span * 255.0)))


def _byte_to_scaled(raw: int, span: float) -> float:
    return raw / 255.0 * span


def _signed_byte(value: float) -> int:
    """Quantise a value in [-1, 1] to a signed byte, clamping outside it."""
    return max(-127, min(127, round(float(value) * 127.0)))


def _fixed_bytes(text: str, size: int) -> bytes:
    """Pack ASCII into exactly ``size`` bytes, space padded and truncated."""
    blob = str(text).encode("ascii", "replace")[:size]
    return blob.ljust(size, b" ")


@dataclass(frozen=True)
class BiomeSnapshot:
    """A read-only view of one biome on one day.

    Attributes:
        biome_name: Stable key (``river_clay``, ``brine_flats``, ``oak_ridge``).
        day_index: Days since the epoch.
        surplus_food: Stored surplus in [0, 1]; spoilage is applied by Tier 2.
        is_wayeb: Whether the calendar is inside the five-day Wayeb' portal.
        tzolkin_label: Human-readable Tzolk'in label for the day.
        agent_names: Sorted-stable lineage names. A tuple, never a set: an
            unordered container makes the tablet hash nondeterministic.
        novelty_n: Empirical Concrescence N in [0, 1].
        velocity_dn: Ingression velocity dN.
        d_eff: 4D participation ratio.
        eco: Biome ecological health in [0, 1].
        trust_cut: Weakest Fiedler cut weight in [0, 1].
        schema_version: Frozen contract version.
    """

    biome_name: str
    day_index: int
    surplus_food: float = 0.0
    is_wayeb: bool = False
    tzolkin_label: str = ""
    agent_names: tuple[str, ...] = ()
    novelty_n: float = 0.0
    velocity_dn: float = 0.0
    d_eff: float = 0.0
    eco: float = 0.0
    trust_cut: float = 0.0
    schema_version: str = SCHEMA_VERSION


@dataclass(frozen=True)
class MeshBeacon:
    """The 32-byte LoRa frame. See ``BEACON_FMT`` for the exact layout.

    Float fields are quantised to a byte on ``pack`` and dequantised on
    ``unpack``; the byte stream, not the floats, is the contract.
    """

    day: int = 0
    biome: int = 0
    is_wayeb: bool = False
    novelty_n: float = 0.0
    pillars: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    loom_seed: tuple[int, int, int] = (0, 0, 0)
    velocity_dn: float = 0.0
    d_eff: float = 0.0
    fiedler: float = 0.0
    phi: float = 0.0
    covenant_mask: int = 0
    motif: tuple[int, int, int] = (0, 0, 0)
    node_id: str = ""
    magic: bytes = BEACON_MAGIC

    #: d_eff is quantised over [0, 8): the GDD's participation ratio is 4-D, so
    #: 8 gives comfortable headroom without wasting the byte.
    D_EFF_SPAN: ClassVar[float] = 8.0

    def pack(self) -> bytes:
        """Serialise to exactly :data:`BEACON_SIZE` bytes, CRC included."""
        if len(self.magic) != 4:
            raise ValueError("beacon magic must be exactly 4 bytes")
        body = struct.pack(
            "!4sHBB4B3Bb3BH3s6s",
            self.magic,
            int(self.day) & 0xFFFF,
            (int(self.biome) & 0x7F) | (0x80 if self.is_wayeb else 0x00),
            _unit_to_byte(self.novelty_n),
            _unit_to_byte(self.pillars[0]),
            _unit_to_byte(self.pillars[1]),
            _unit_to_byte(self.pillars[2]),
            _unit_to_byte(self.pillars[3]),
            int(self.loom_seed[0]) & 0xFF,
            int(self.loom_seed[1]) & 0xFF,
            int(self.loom_seed[2]) & 0xFF,
            _signed_byte(self.velocity_dn),
            _scaled_to_byte(self.d_eff, self.D_EFF_SPAN),
            _unit_to_byte(self.fiedler),
            _unit_to_byte(self.phi),
            int(self.covenant_mask) & 0xFFFF,
            bytes(max(0, min(4, int(t))) for t in self.motif),
            _fixed_bytes(self.node_id, 6),
        )
        return body + struct.pack("!H", crc16_ccitt(body))

    @classmethod
    def unpack(cls, blob: bytes) -> MeshBeacon:
        """Parse and verify a 32-byte frame.

        Raises:
            ValueError: if the length is wrong, the magic is foreign, or the
                CRC does not match the payload.
        """
        if len(blob) != BEACON_SIZE:
            raise ValueError(f"beacon must be {BEACON_SIZE} bytes, got {len(blob)}")
        if blob[:4] != BEACON_MAGIC:
            raise ValueError(f"foreign magic {blob[:4]!r}: not a SCYC beacon")
        body, checksum = blob[:-2], struct.unpack("!H", blob[-2:])[0]
        expected = crc16_ccitt(body)
        if checksum != expected:
            raise ValueError(
                f"crc mismatch: frame says 0x{checksum:04X}, payload is 0x{expected:04X}"
            )
        (
            magic, day, biome_byte, novelty, g, b_, s, d, seed0, seed1, seed2,
            velocity, d_eff, fiedler, phi, mask, motif, node,
        ) = struct.unpack("!4sHBB4B3Bb3BH3s6s", body)
        if magic != BEACON_MAGIC:
            raise ValueError(f"foreign magic {magic!r}: not a SCYC beacon")
        return cls(
            day=day,
            biome=biome_byte & 0x7F,
            is_wayeb=bool(biome_byte & 0x80),
            novelty_n=_byte_to_unit(novelty),
            pillars=(_byte_to_unit(g), _byte_to_unit(b_), _byte_to_unit(s), _byte_to_unit(d)),
            loom_seed=(seed0, seed1, seed2),
            velocity_dn=velocity / 127.0,
            d_eff=_byte_to_scaled(d_eff, cls.D_EFF_SPAN),
            fiedler=_byte_to_unit(fiedler),
            phi=_byte_to_unit(phi),
            covenant_mask=mask,
            motif=(int(motif[0]), int(motif[1]), int(motif[2])),
            node_id=node.decode("ascii", "replace").rstrip(),
            magic=magic,
        )


__all__ = [
    "BEACON_FMT",
    "BEACON_MAGIC",
    "BEACON_SIZE",
    "SCHEMA_VERSION",
    "BiomeSnapshot",
    "MeshBeacon",
    "crc16_ccitt",
]
