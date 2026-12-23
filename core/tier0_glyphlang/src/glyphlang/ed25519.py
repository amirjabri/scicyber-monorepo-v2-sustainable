"""Tier 0 strict pure-Python RFC 8032 Ed25519 verification (SUF-CMA & SBS hardened).

Security boundary:
  - verify_ed25519() is safe for production verification in pure Python: it enforces
    strict canonical encodings for A and R (rejecting y >= P and non-canonical x=0
    sign bits), rejects all 8 small-order torsion points on both A and R (closing
    universal-signature neutral-point forgeries), rejects S >= L, and checks the
    cofactorless equation [S]B == R + [k]A.
  - test_sign_ed25519() is provided strictly for deterministic offline tests and KATs.
    Production private-key signing MUST delegate to a constant-time native or
    hardware SignerPort (e.g., Android StrongBox / OpenSSL) in Tier 3.
"""

from __future__ import annotations

import hashlib

P: int = (1 << 255) - 19
L: int = (1 << 252) + 27742317777372353535851937790883648493
D: int = (-121665 * pow(121666, P - 2, P)) % P
SQRT_M1: int = pow(2, (P - 1) // 4, P)

Point = tuple[int, int, int, int]
IDENTITY: Point = (0, 1, 1, 0)


def _xrecover(y: int) -> int | None:
    xx = (y * y - 1) * pow(D * y * y + 1, P - 2, P) % P
    x = pow(xx, (P + 3) // 8, P)
    if (x * x - xx) % P != 0:
        x = (x * SQRT_M1) % P
    if (x * x - xx) % P != 0:
        return None
    if x % 2 != 0:
        x = P - x
    return x


_BY: int = (4 * pow(5, P - 2, P)) % P
_BX: int = _xrecover(_BY)  # type: ignore[assignment]
BASE_POINT: Point = (_BX, _BY, 1, (_BX * _BY) % P)


def _point_add(p1: Point, p2: Point) -> Point:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % P
    b = ((y1 + x1) * (y2 + x2)) % P
    c = (t1 * 2 * D * t2) % P
    dd = (z1 * 2 * z2) % P
    e = (b - a) % P
    f = (dd - c) % P
    g = (dd + c) % P
    h = (b + a) % P
    return ((e * f) % P, (g * h) % P, (f * g) % P, (e * h) % P)


def _point_mul(scalar: int, pt: Point) -> Point:
    q = IDENTITY
    addend = pt
    s = scalar
    while s > 0:
        if s & 1:
            q = _point_add(q, addend)
        addend = _point_add(addend, addend)
        s >>= 1
    return q


def _point_equal(p1: Point, p2: Point) -> bool:
    return (
        (p1[0] * p2[2] - p2[0] * p1[2]) % P == 0
        and (p1[1] * p2[2] - p2[1] * p1[2]) % P == 0
    )


def _encode_point(pt: Point) -> bytes:
    x, y, z, _ = pt
    zi = pow(z, P - 2, P)
    x = (x * zi) % P
    y = (y * zi) % P
    out = bytearray(y.to_bytes(32, "little"))
    if x & 1:
        out[31] |= 0x80
    return bytes(out)


def _decode_point_strict(data: bytes) -> Point | None:
    """Decode compressed Edwards point, rejecting off-curve and non-canonical inputs."""
    if len(data) != 32:
        return None
    raw = int.from_bytes(data, "little")
    sign = (raw >> 255) & 1
    y = raw & ((1 << 255) - 1)
    if y >= P:
        return None
    x = _xrecover(y)
    if x is None:
        return None
    if x == 0 and sign == 1:
        return None
    if (x & 1) != sign:
        x = P - x
    return (x, y, 1, (x * y) % P)


def _is_small_order(pt: Point) -> bool:
    return _point_equal(_point_mul(8, pt), IDENTITY)


def is_small_order_bytes(point_bytes: bytes) -> bool:
    """Return True if point_bytes decodes to one of the 8 small-order torsion points."""
    pt = _decode_point_strict(point_bytes)
    if pt is None:
        return False
    return _is_small_order(pt)


def is_valid_public_key(public_key: bytes) -> bool:
    """Return True iff public_key is canonical, on-curve, and not small-order."""
    pt = _decode_point_strict(public_key)
    if pt is None:
        return False
    return not _is_small_order(pt)


def derive_public_key(secret_seed: bytes) -> bytes:
    """Derive 32-byte RFC 8032 Ed25519 public key from a 32-byte secret seed."""
    if len(secret_seed) != 32:
        raise ValueError("Ed25519 secret seed must be exactly 32 bytes")
    digest = hashlib.sha512(secret_seed).digest()
    clamped = bytearray(digest[:32])
    clamped[0] &= 248
    clamped[31] &= 63
    clamped[31] |= 64
    scalar = int.from_bytes(clamped, "little")
    return _encode_point(_point_mul(scalar, BASE_POINT))


def test_sign_ed25519(secret_seed: bytes, message: bytes) -> bytes:
    """Deterministic RFC 8032 Ed25519 signing for offline tests/KATs ONLY.

    Do not call in production mobile/server builds with live keys; delegate
    signing to a constant-time Tier 3 SignerPort instead.
    """
    if len(secret_seed) != 32:
        raise ValueError("Ed25519 secret seed must be exactly 32 bytes")
    digest = hashlib.sha512(secret_seed).digest()
    clamped = bytearray(digest[:32])
    clamped[0] &= 248
    clamped[31] &= 63
    clamped[31] |= 64
    scalar = int.from_bytes(clamped, "little")
    prefix = digest[32:]
    pk = _encode_point(_point_mul(scalar, BASE_POINT))

    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % L
    r_bytes = _encode_point(_point_mul(r, BASE_POINT))
    k = int.from_bytes(hashlib.sha512(r_bytes + pk + message).digest(), "little") % L
    s = (r + k * scalar) % L
    return r_bytes + s.to_bytes(32, "little")


def verify_ed25519(public_key: bytes, signature: bytes, message: bytes) -> bool:
    """Strict RFC 8032 verification rejecting small-order A/R, non-canonical points, and S >= L."""
    if len(public_key) != 32 or len(signature) != 64:
        return False

    a_pt = _decode_point_strict(public_key)
    if a_pt is None or _is_small_order(a_pt):
        return False

    r_bytes = signature[:32]
    s_int = int.from_bytes(signature[32:], "little")
    if s_int >= L:
        return False

    r_pt = _decode_point_strict(r_bytes)
    if r_pt is None or _is_small_order(r_pt):
        return False

    k = int.from_bytes(hashlib.sha512(r_bytes + public_key + message).digest(), "little") % L
    lhs = _point_mul(s_int, BASE_POINT)
    rhs = _point_add(r_pt, _point_mul(k, a_pt))
    return _point_equal(lhs, rhs)
