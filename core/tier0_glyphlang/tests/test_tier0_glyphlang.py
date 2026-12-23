import json
import unittest
from pathlib import Path

from glyphlang import (
    ActorRole,
    AnalogicalGlyphError,
    ClayTablet,
    EventId,
    LatentLoopTelemetry,
    RecurrentSteeringSchedule,
    SignedEventEnvelope,
    WIRE_VERSION,
    canonical_sha256,
    derive_public_key,
    is_small_order_bytes,
    is_valid_public_key,
    stable_set,
    test_sign_ed25519,
    validate_analogical_glyph,
    verify_ed25519,
)
from glyphlang.ed25519 import L, P


class TestTier0Glyphlang(unittest.TestCase):
    def test_wire_version_preserved(self) -> None:
        self.assertEqual(WIRE_VERSION, 1)

    def test_stable_set_deterministic(self) -> None:
        self.assertEqual(stable_set(["b", "a", "b", "c"]), ("a", "b", "c"))

    def test_rfc8032_ed25519_vectors_and_strict_rejections(self) -> None:
        data_path = Path(__file__).parent / "data" / "rfc8032_vectors.json"
        bundle = json.loads(data_path.read_text(encoding="utf-8"))

        for vec in bundle["vectors"]:
            sk = bytes.fromhex(vec["secret_key_hex"])
            pk = bytes.fromhex(vec["public_key_hex"])
            msg = bytes.fromhex(vec["message_hex"])
            sig = bytes.fromhex(vec["signature_hex"])

            self.assertEqual(derive_public_key(sk), pk, msg=vec["name"])
            self.assertEqual(test_sign_ed25519(sk, msg), sig, msg=vec["name"])
            self.assertTrue(is_valid_public_key(pk), msg=vec["name"])
            self.assertTrue(verify_ed25519(pk, sig, msg), msg=vec["name"])

            self.assertFalse(verify_ed25519(pk, sig, msg + b"x"), msg=vec["name"])

            s_val = int.from_bytes(sig[32:], "little")
            if s_val + L < (1 << 256):
                malleated_sig = sig[:32] + (s_val + L).to_bytes(32, "little")
                self.assertFalse(verify_ed25519(pk, malleated_sig, msg), msg=vec["name"])

        torsion_points = [bytes.fromhex(h) for h in bundle["small_order_points_hex"]]
        self.assertEqual(len(torsion_points), 8)
        for tp in torsion_points:
            self.assertTrue(is_small_order_bytes(tp))
            self.assertFalse(is_valid_public_key(tp))
            forged_sig = tp + bytes(32)
            self.assertFalse(verify_ed25519(tp, forged_sig, b"any message"))

        non_canonical_y = (P + 1).to_bytes(32, "little")
        self.assertFalse(is_valid_public_key(non_canonical_y))

    def test_causal_event_id_ordering_and_signed_envelope(self) -> None:
        e1 = EventId(lamport_clock=1, actor_id="alice", digest="aaa")
        e2 = EventId(lamport_clock=1, actor_id="bob", digest="000")
        e3 = EventId(lamport_clock=2, actor_id="alice", digest="000")
        self.assertEqual(sorted([e3, e2, e1]), [e1, e2, e3])

        sk = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
        pk_hex = derive_public_key(sk).hex()
        unsigned = SignedEventEnvelope(
            event_id=e1,
            epoch=1,
            actor_id="alice",
            proposal_kind="transfer",
            payload=(("amount_micro", 500_000), ("to", "bob")),
            public_key_hex=pk_hex,
            signature_hex="",
        )
        sig_hex = test_sign_ed25519(sk, unsigned.signing_bytes()).hex()
        signed = SignedEventEnvelope(
            event_id=unsigned.event_id,
            epoch=unsigned.epoch,
            actor_id=unsigned.actor_id,
            proposal_kind=unsigned.proposal_kind,
            payload=unsigned.payload,
            public_key_hex=pk_hex,
            signature_hex=sig_hex,
        )
        self.assertTrue(signed.verify_signature())
        self.assertEqual(ActorRole.PEER.value, "peer")

    def test_analogical_glyph_order_invariant_digest(self) -> None:
        payload_a = {
            "source_domain": "kula_ring_exchange",
            "target_domain": "multi_agent_review",
            "shared_invariant": "3-cycle routing prevents bilateral lock-in.",
            "variable_map": [["shell_flow", "review_token"], ["clique", "sycophancy"]],
            "falsifier": "Measure seeded defect escape rate over 20 randomized review rounds.",
        }
        payload_b = dict(payload_a)
        payload_b["variable_map"] = [["clique", "sycophancy"], ["shell_flow", "review_token"]]

        ga = validate_analogical_glyph(payload_a)
        gb = validate_analogical_glyph(payload_b)
        self.assertEqual(ga.digest(), gb.digest())

    def test_analogical_glyph_rejects_same_domain_and_short_falsifier(self) -> None:
        base = {
            "source_domain": "ecology",
            "target_domain": "Ecology",
            "shared_invariant": "Loops stabilize.",
            "variable_map": [["a", "b"], ["c", "d"]],
            "falsifier": "Test whether removing the loop increases variance over 50 runs.",
        }
        with self.assertRaises(AnalogicalGlyphError):
            validate_analogical_glyph(base)

        bad_falsifier = dict(base, target_domain="microgrid", falsifier="too short")
        with self.assertRaises(AnalogicalGlyphError):
            validate_analogical_glyph(bad_falsifier)

    def test_clay_tablet_seals_domain_and_causal_frontier(self) -> None:
        t1 = ClayTablet(
            epoch=1,
            prev_tablet_digest="0" * 64,
            surviving_glyph_digests=("b", "a"),
            invariant_summary="epoch-1-clean",
            mean_kula_ratio=0.5,
            mean_ftle=0.52,
            domain_state_digest=canonical_sha256({"season": "spring"}),
            ledger_digest=canonical_sha256({"sum": 0}),
            causal_frontier=(("bob", 4), ("alice", 3)),
        )
        t2 = ClayTablet(
            epoch=1,
            prev_tablet_digest="0" * 64,
            surviving_glyph_digests=("a", "b"),
            invariant_summary="epoch-1-clean",
            mean_kula_ratio=0.5,
            mean_ftle=0.52,
            domain_state_digest=canonical_sha256({"season": "spring"}),
            ledger_digest=canonical_sha256({"sum": 0}),
            causal_frontier=(("alice", 3), ("bob", 4)),
        )
        self.assertEqual(t1.digest(), t2.digest())
        sched = RecurrentSteeringSchedule("analogical_iso", (0.7, 0.3, 0.0, 0.0), 4, 4, 8, 20)
        tele = LatentLoopTelemetry((0.25, 0.12, 0.05), 3.6, 512)
        self.assertEqual(sched.min_loops, 4)
        self.assertEqual(tele.kv_tokens_used, 512)


if __name__ == "__main__":
    unittest.main()
