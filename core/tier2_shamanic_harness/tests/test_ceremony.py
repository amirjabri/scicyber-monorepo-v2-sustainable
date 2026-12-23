import unittest

from shamanic_engine import (
    ENVIRONMENT_SEAT,
    PARTICIPANT_SEATS,
    PHASE_PRIORITY,
    SEAT_COUNT,
    TRICKSTER_SEAT,
    CeremonyArcConfig,
    CeremonyArcState,
    HecdeTelemetry,
    PerceptualFrame,
    RitualPhase,
    SeatRole,
    SeatSignal,
    advance_ceremony_arc,
    participation_ratio,
    seat_role,
)


class TestCeremonyContracts(unittest.TestCase):
    def test_seat_topology_constants_and_roles(self) -> None:
        self.assertEqual(SEAT_COUNT, 7)
        self.assertEqual(ENVIRONMENT_SEAT, 0)
        self.assertEqual(TRICKSTER_SEAT, 6)
        self.assertEqual(PARTICIPANT_SEATS, (1, 2, 3, 4, 5))
        self.assertIs(seat_role(0), SeatRole.ENVIRONMENT)
        self.assertIs(seat_role(6), SeatRole.TRICKSTER)
        for seat in PARTICIPANT_SEATS:
            self.assertIs(seat_role(seat), SeatRole.PARTICIPANT)
        for bad in (-1, 7, 99):
            with self.assertRaises(ValueError):
                seat_role(bad)

    def test_phase_priority_is_strict_order(self) -> None:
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
        self.assertEqual(set(PHASE_PRIORITY), set(RitualPhase))

    def test_seat_signal_validation(self) -> None:
        sig = SeatSignal(seat=1, phase=0.25, frequency_hz=5.0, energy=0.5, contour=(0.1, 0.2))
        self.assertEqual(sig.seat, 1)
        self.assertEqual(sig.contour, (0.1, 0.2))
        with self.assertRaises(TypeError):
            SeatSignal(seat=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SeatSignal(seat=7)
        with self.assertRaises(ValueError):
            SeatSignal(seat=1, frequency_hz=0.0)
        with self.assertRaises(ValueError):
            SeatSignal(seat=1, energy=-0.1)
        with self.assertRaises(ValueError):
            SeatSignal(seat=1, initiations=-0.1)
        with self.assertRaises(TypeError):
            SeatSignal(seat=1, active=1)  # type: ignore[arg-type]

    def test_hecde_telemetry_defaults_and_finite_guard(self) -> None:
        tele = HecdeTelemetry()
        self.assertEqual(tele.attractor_xyz, (0.0, 0.0, 0.0))
        self.assertEqual(tele.tangent_xyz, (0.0, 0.0, 1.0))
        self.assertAlmostEqual(tele.b_param, 0.2, places=9)
        with self.assertRaises(ValueError):
            HecdeTelemetry(ftle=float("nan"))
        with self.assertRaises(ValueError):
            HecdeTelemetry(attractor_xyz=(0.0, 0.0))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            HecdeTelemetry(cbf_intervened=1)  # type: ignore[arg-type]

    def test_perceptual_frame_defaults_and_guards(self) -> None:
        frame = PerceptualFrame(seats=(SeatSignal(seat=1),))
        self.assertEqual(frame.glyph_intent, "warn_drought")
        self.assertEqual(frame.control, (0.0, 0.0))
        self.assertEqual(frame.day_index, 0)
        with self.assertRaises(ValueError):
            PerceptualFrame(seats=(SeatSignal(seat=1), SeatSignal(seat=1)))
        with self.assertRaises(TypeError):
            PerceptualFrame(seats=("nope",))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            PerceptualFrame(loom_seed=(1, 2))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            PerceptualFrame(day_index=-1)
        with self.assertRaises(ValueError):
            PerceptualFrame(silence_s=-0.1)

    def test_arc_config_rejects_inconsistent_limits(self) -> None:
        self.assertEqual(CeremonyArcConfig().return_after_s, 2.0)
        with self.assertRaises(ValueError):
            CeremonyArcConfig(driving_min_hz=7.0, driving_max_hz=7.0)
        with self.assertRaises(ValueError):
            CeremonyArcConfig(return_after_s=0.1, driving_hold_s=0.5)
        with self.assertRaises(ValueError):
            CeremonyArcConfig(ember_dim_target=1.5)
        with self.assertRaises(ValueError):
            CeremonyArcConfig(resting_hz=0.0)


class TestCeremonyArc(unittest.TestCase):
    @staticmethod
    def _driving_frame(silence_s: float = 0.0) -> PerceptualFrame:
        seats = tuple(SeatSignal(seat=i, frequency_hz=5.0) for i in PARTICIPANT_SEATS)
        return PerceptualFrame(seats=seats, silence_s=silence_s)

    def test_driving_hold_and_return_cadence(self) -> None:
        cfg = CeremonyArcConfig()
        state = CeremonyArcState()
        frame = self._driving_frame()
        decisions = []
        for _ in range(12):
            state, decision = advance_ceremony_arc(frame, state, 0.25, cfg)
            decisions.append(decision)
        # 0.25 s: not yet at the 0.5 s driving hold; 0.5 s: driving triggers
        self.assertFalse(decisions[0].driving)
        self.assertTrue(decisions[1].driving)
        # 2.0 s of sustained 5 Hz energy triggers RETURN_CADENCE
        self.assertFalse(decisions[6].return_cadence)
        self.assertTrue(decisions[7].return_cadence)
        self.assertTrue(decisions[7].override_trickster)
        self.assertTrue(state.return_active)

    def test_return_cadence_relaxes_to_resting_hz(self) -> None:
        cfg = CeremonyArcConfig()
        state = CeremonyArcState(return_active=True, cadence_hz=5.0)
        frame = PerceptualFrame(seats=(SeatSignal(seat=1, frequency_hz=1.0),))
        state, first = advance_ceremony_arc(frame, state, 0.25, cfg)
        self.assertTrue(first.return_cadence)
        self.assertLess(state.cadence_hz, 5.0)
        for _ in range(20):
            state, _decision = advance_ceremony_arc(frame, state, 0.25, cfg)
        self.assertFalse(state.return_active)
        self.assertAlmostEqual(state.cadence_hz, cfg.resting_hz, places=9)

    def test_silence_triggers_ember_stillness(self) -> None:
        cfg = CeremonyArcConfig()
        frame = PerceptualFrame(seats=(SeatSignal(seat=1, frequency_hz=1.0),), silence_s=4.0)
        state = CeremonyArcState()
        decision = None
        for _ in range(40):
            state, decision = advance_ceremony_arc(frame, state, 0.5, cfg)
        assert decision is not None
        self.assertTrue(decision.ember_stillness)
        self.assertTrue(decision.override_trickster)
        self.assertAlmostEqual(state.ember_dim_factor, cfg.ember_dim_target, places=2)
        self.assertAlmostEqual(state.perceptual_gain, cfg.ember_perceptual_gain_target, places=2)
        self.assertGreater(state.perceptual_gain, 1.0)

    def test_environment_seat_is_excluded_from_observed_frequency(self) -> None:
        # Only seat 0 (ENVIRONMENT_SEAT) reports energy -> observed frequency is 0.0
        frame = PerceptualFrame(seats=(SeatSignal(seat=ENVIRONMENT_SEAT, frequency_hz=5.0),))
        state, decision = advance_ceremony_arc(frame, CeremonyArcState(), 0.5)
        self.assertFalse(decision.driving)
        self.assertFalse(decision.return_cadence)
        self.assertEqual(state.driving_s, 0.0)

    def test_arc_rejects_non_positive_dt(self) -> None:
        with self.assertRaises(ValueError):
            advance_ceremony_arc(PerceptualFrame(), CeremonyArcState(), 0.0)
        with self.assertRaises(ValueError):
            advance_ceremony_arc(PerceptualFrame(), CeremonyArcState(), -1.0)

    def test_participation_ratio_bounds_and_guards(self) -> None:
        self.assertEqual(participation_ratio((0.0, 0.0, 0.0, 0.0)), 1.0)
        self.assertAlmostEqual(participation_ratio((1.0, 0.0, 0.0, 0.0)), 1.0, places=9)
        self.assertAlmostEqual(participation_ratio((1.0, 1.0, 1.0, 1.0)), 4.0, places=9)
        self.assertAlmostEqual(participation_ratio((1.0, 1.0, 0.0, 0.0)), 2.0, places=9)
        self.assertTrue(1.0 <= participation_ratio((0.3, 0.7, 0.1, 0.9)) <= 4.0)
        with self.assertRaises(ValueError):
            participation_ratio((1.0, 2.0, 3.0))
        with self.assertRaises(ValueError):
            participation_ratio((1.0, float("nan"), 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
