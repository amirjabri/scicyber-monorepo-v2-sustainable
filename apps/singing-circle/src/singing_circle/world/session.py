"""The live room session: analyzer -> trust -> WorldRunner -> controller -> tablet.

This is the only place where Tier 3 composes the tiers:

* the analyzer produces behavioral metrics (Tier 3),
* ``snapshot_to_topology`` maps them plus the world snapshot into Tier 1,
* ``HyperspaceAlphaController`` decides the regime and gain,
* ``GL-HONEST-06`` is enforced through ``GlyphRuleSet`` + the Tier 2 truth
  validator before a ritual is applied,
* a legal ritual mutates the next ``WorldRunner.step_day`` and is broadcast,
* a *Wayeb'* day whose 13-day Trecena window passes the Kiln Gate fires a
  ``ClayTablet`` into the hub's SQLite archive.

Determinism: one injected ``random.Random``, sorted iteration everywhere, no
clock inside the session (the ``BeatClock`` is a pure counter), and the archive
timestamp/clock are injected through ``ServerConfig``.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Any

from singing_circle.daykeeper.contracts import BiomeSnapshot
from singing_circle.daykeeper.protocol import (
    ClayTablet,
    IntentGlyph,
    fire_clay_tablet,
    verify_and_render_tablet,
)
from singing_circle._engine.scicyber import (
    GlyphRuleSet,
    HyperspaceAlphaController,
    SteeringDecision,
    TopologyState,
    TruthContext,
    participation_ratio,
)
from singing_circle._engine.tribe import (
    BalanceConfig,
    TrustGraph,
    WorldRunner,
    glyphlang_truth_validator,
    snapshot_to_topology,
)
from singing_circle._engine.tribe.meme_ecology import CLASH_PAIR, NORMS
from singing_circle._engine.tribe.oral_archive import TRECENA_DAYS, evaluate_trecena
from singing_circle._engine.tribe.world import HAAB_DAYS

from .analyzer import BehavioralAnalyzer, NoteEvent, WindowMetrics
from .archive_store import ArchiveStore
from .calendar import tzolkin_label
from .clock import BeatClock
from .config import ServerConfig
from .wire import ErrorCode, canonical_intent, draft_event, glyph_event, reject

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids a runtime cycle
    from .rooms import SeatView

SEAT_NAMES: tuple[str, ...] = tuple(f"seat_{index}" for index in range(7))
SACRED_COVENANT_ID = "sacred_commons_larder"
SOFT_TABLET_TAGS: dict[str, str] = {
    "offer_feast": "feast_keeping",
    "warn_drought": "drought_reading",
    "request_bridge": "weir_building",
    "call_mirror": "face_mirroring",
    "propose_covenant": "covenant_singing",
    "gift_tablet": "tablet_gifting",
}


def _room_seed(seed: int, room_id: str) -> int:
    """Derive a stable seed so two rooms never share a world by accident."""
    digest = hashlib.sha256(room_id.encode("utf-8")).digest()
    return (int(seed) * 1_000_003) ^ int.from_bytes(digest[:8], "big")


def _clamp01(value: float) -> float:
    """Clamp a number into ``[0, 1]``."""
    return max(0.0, min(value, 1.0))


@dataclass(frozen=True)
class NoteResult:
    """The server's answer to one note frame."""

    ok: bool
    code: str | None = None
    reason: str = "ok"
    beat_phase: int = 0
    snapped: bool = False


@dataclass(frozen=True)
class StageResult:
    """The server's answer to one staged-loop frame."""

    ok: bool
    code: str | None = None
    reason: str = "ok"
    steps: tuple[tuple[int, int], ...] = ()
    glyph: str | None = None


@dataclass(frozen=True)
class GlyphDecision:
    """The server's answer to one ritual frame."""

    accepted: bool
    intent: str
    code: str | None = None
    reason: str = "ok"
    effects: tuple[str, ...] = ()


@dataclass
class PendingEffects:
    """Legal rituals waiting for the next world step (consumed once)."""

    feast: bool = False
    warning: tuple[str, int] | None = None
    bridge: bool = False
    mirror: bool = False
    covenant: bool = False


@dataclass(frozen=True)
class DayRecord:
    """One closed day, kept for the 13-day Trecena window."""

    day: int
    novelty: float
    d_eff: float
    tzolkin: str
    wayeb: bool
    interlocks: int
    reliefs: int
    skills: tuple[str, ...]
    glyphs: tuple[str, ...]


@dataclass(frozen=True)
class DayOutcome:
    """The structured result of closing one ritual window."""

    day: int
    state: dict[str, Any]
    metrics: WindowMetrics
    topology: TopologyState
    decision: SteeringDecision
    tablet: ClayTablet | None = None
    tablet_event: dict[str, Any] | None = None
    tablet_error: str | None = None
    gate: str | None = None
    events: tuple[dict[str, Any], ...] = ()
    glyph_events: tuple[dict[str, Any], ...] = ()
    stage_rejects: tuple[tuple[int, dict[str, Any]], ...] = ()


class RoomSession:
    """One room's deterministic world, circle, controller and archive bridge."""

    def __init__(
        self,
        room_id: str,
        seat_views: Callable[[], tuple[SeatView, ...]],
        *,
        config: ServerConfig,
        balance: BalanceConfig,
        archive: ArchiveStore,
        world: WorldRunner | None = None,
    ) -> None:
        self.room_id = room_id
        self.config = config
        self.balance = balance
        self.archive = archive
        self.seat_views = seat_views
        self.seed = _room_seed(config.seed, room_id)
        self.rng = random.Random(self.seed)
        self.world = world if world is not None else WorldRunner.boot(self.seed)
        if world is None:
            self.world.day_index = int(config.start_day)
        self.clock = BeatClock(balance.circle.window_beats)
        self.analyzer = BehavioralAnalyzer(balance.circle)
        self.circle = TrustGraph.uniform(SEAT_NAMES, 0.5)
        self.legacy = archive.bootstrap(room_id)
        legacy_hash = self.legacy.get("tablet_hash")
        self.latest_hash: str | None = None if legacy_hash is None else str(legacy_hash)
        self.history: list[DayRecord] = []
        self.pending = PendingEffects()
        self.bloom = 0.0
        self.velocity_dn = 0.0
        self.last_metrics = self.analyzer.metrics()
        self.last_d_eff = participation_ratio(self._pillars(self.last_metrics))
        self.last_decision: SteeringDecision | None = None
        self.last_warnings: list[str] = []
        self.events: list[dict[str, Any]] = []
        self.stage_present = False
        self.notes_this_window: dict[int, int] = {}
        self.staged_patterns: dict[int, tuple[tuple[int, int], ...]] = {}
        self.active_patterns: dict[int, tuple[tuple[int, int], ...]] = {}
        self.staged_glyphs: dict[int, str | None] = {}
        self.stage_seats: set[int] = set()
        self.stage_updates_window: dict[int, int] = {}
        self.glyphs_this_window: dict[int, int] = {}
        self.glyph_tags_window: set[str] = set()
        self.glyph_intents_window: list[str] = []
        self.reliefs_window = 0
        self.last_gate: str | None = None
        self.last_tablet_window: int | None = None
        self._controller = HyperspaceAlphaController()
        self._rules = GlyphRuleSet(
            allowed_symbols=frozenset(intent.value for intent in IntentGlyph),
            truth_validator=glyphlang_truth_validator,
        )
        self.auto_steps: tuple[tuple[int, int], ...] = ()
        self.auto_active = False
        self._ancestor_key: tuple[int, str | None] | None = None
        self._ancestor_cache: dict[str, Any] | None = None

    # -- small projections ----------------------------------------------
    @property
    def beat(self) -> int:
        return self.clock.beat

    @property
    def window(self) -> int:
        return self.clock.window

    def is_wayeb(self) -> bool:
        return self.world.is_wayeb(self.world.day_index)

    def _views(self) -> tuple[SeatView, ...]:
        return self.seat_views()

    def _view(self, seat: int) -> SeatView:
        for view in self._views():
            if view.index == seat:
                return view
        raise KeyError(f"unknown seat {seat}")

    def _known_seat(self, seat: int) -> bool:
        """Whether the room actually hosts this seat index."""
        return any(view.index == seat for view in self._views())

    def _seat_biome(self, seat: int) -> str:
        return self._view(seat).biome

    @staticmethod
    def _pillars(metrics: WindowMetrics) -> tuple[float, float, float, float]:
        if metrics.notes == 0 or metrics.active_seats < 2:
            sharing = 0.0
        else:
            sharing = 1.0 - metrics.normalized_dominance
        return (
            metrics.phase_coherence,
            metrics.turn_taking_balance,
            metrics.motif_entropy,
            sharing,
        )

    def _potency(self, metrics: WindowMetrics) -> float:
        weights = self.balance.concrescence.weights
        return sum(
            weight * pillar for weight, pillar in zip(weights, self._pillars(metrics))
        )

    def _circle_mean(self) -> float:
        matrix = self.circle.symmetrized()
        count = len(matrix)
        if count < 2:
            return 0.0
        total = sum(
            matrix[i][j] for i in range(count) for j in range(count) if i != j
        )
        return total / (count * (count - 1))

    def _biome(self, name: str) -> Any:
        return self.world.lattice.get(name)

    def _most_distressed(self) -> str:
        threshold = self.balance.ecology.famine_threshold
        biome = min(
            self.world.lattice.biomes,
            key=lambda item: (
                -max(0.0, threshold - item.surplus),
                -max(0.0, self.balance.ecology.allee_cliff - item.eco),
                item.name,
            ),
        )
        return biome.name

    def _event(self, kind: str, **detail: Any) -> dict[str, Any]:
        return {"kind": kind, "day": self.world.day_index, "detail": detail}

    def most_distressed(self) -> str:
        """The public default target for a ritual (most endangered biome)."""
        return self._most_distressed()

    # -- M5.4 sensory telemetry -----------------------------------------
    def _meme_summary(self) -> dict[str, Any]:
        """Compact meme ecology telemetry pulled from ``WorldRunner``."""
        memes = self.world.memes
        registry = self.world.registry.matrix
        n = len(NORMS)
        biomes = max(1, len(memes.biomes))
        clash_penalty = sum(
            max(0.0, -registry[k][l]) for k in range(n) for l in range(k + 1, n)
        )
        harmony_bonus = sum(
            max(0.0, registry[k][l]) for k in range(n) for l in range(k + 1, n)
        )
        clash_scale = clash_penalty * 0.5 * biomes
        harmony_scale = harmony_bonus * 0.5 * biomes
        clash = _clamp01(memes.clash_phi() / clash_scale) if clash_scale > 0 else 0.0
        harmony = (
            _clamp01(memes.harmony_phi() / harmony_scale)
            if harmony_scale > 0
            else 0.0
        )
        norms = [
            self._round(sum(memes.freqs(biome)[k] for biome in memes.biomes) / biomes)
            for k in range(n)
        ]
        return {
            "clash": self._round(clash),
            "harmony": self._round(harmony),
            "norms": norms,
            "covenants": len(self.world.registry.synthesized),
        }

    def _ancestor(self) -> dict[str, Any] | None:
        """The room's most recent sealed tablet as cultural-ROM telemetry."""
        count = self.archive.count(self.room_id)
        if count == 0:
            return None
        key = (count, self.latest_hash)
        if self._ancestor_key == key:
            return self._ancestor_cache
        record = self.archive.latest(self.room_id)
        if record is None:
            return None
        tablet = self.archive.load(record.tablet_hash)
        valid, _fold, grid = verify_and_render_tablet(tablet)
        self._ancestor_cache = {
            "generation": count + 1,
            "digest": tablet.tablet_hash,
            "motif": [int(tone) for tone in tablet.motif_tones],
            "grid": grid if valid else None,
        }
        self._ancestor_key = key
        return self._ancestor_cache

    def _trickster_active(self) -> bool:
        """Whether the unoccupied Seat 6 should fire counter-steps this bar."""
        if not self._known_seat(6) or self._view(6).connected:
            return False
        if self.last_decision is None:
            return False
        cfg = self.balance.circle
        prior = self.last_metrics
        habit = (
            cfg.trickster_habit_trigger
            and self.last_decision.regime.value == "habit"
            and prior.habit
        )
        dominant = (
            prior.active_seats >= 2
            and prior.dominance >= cfg.trickster_dominance_threshold
        )
        return habit or dominant

    def _trickster_steps(self) -> tuple[tuple[int, int], ...]:
        """Deterministic syncopated counter-steps in the current bar's gaps."""
        profile = self.analyzer.phase_profile()
        width = self.clock.beats_per_window
        occupy = {phase: len(stones) for phase, stones in profile.items()}
        priority = [2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15, 0, 8, 4, 12]
        order = sorted(
            range(width),
            key=lambda phase: (occupy.get(phase, 0), priority.index(phase))
            if phase in priority
            else (occupy.get(phase, 0), width + phase),
        )
        injected = min(int(self.balance.circle.trickster_injected_steps), width)
        complement = self.balance.circle.complementary_steps or (2,)
        steps: list[tuple[int, int]] = []
        for index, phase in enumerate(sorted(order[:injected])):
            answer: int | None = None
            for gap in range(1, self.balance.circle.interlock_gap_max + 1):
                neighbour = (phase - gap) % width
                if profile.get(neighbour):
                    answer = min(profile[neighbour])
                    break
            offset = complement[index % len(complement)]
            stone = (answer + offset) % 5 if answer is not None else offset % 5
            steps.append((phase, int(stone)))
        return tuple(steps)

    def reset(self) -> None:
        """Drop per-bar autonomous and cached cultural-ROM state."""
        self.auto_steps = ()
        self.auto_active = False
        self._ancestor_key = None
        self._ancestor_cache = None

    # -- staged loop -----------------------------------------------------
    def stage(
        self,
        seat: int,
        steps: tuple[tuple[int, int], ...] | list[tuple[int, int]],
        glyph: str | None,
    ) -> StageResult:
        """Store a full next-bar pattern and optionally arm a ritual."""
        if not 0 <= int(seat) < 7:
            return StageResult(False, ErrorCode.NOT_JOINED.value, "unknown seat")
        if not self._known_seat(seat) or not self._view(seat).connected:
            return StageResult(False, ErrorCode.NOT_JOINED.value, "seat is not connected")
        limit = self.balance.circle.max_notes_per_seat_per_window
        if len(steps) > limit:
            return StageResult(False, ErrorCode.BAD_STAGE.value, f"steps is limited to {limit}")
        normalized: list[tuple[int, int]] = []
        seen: set[int] = set()
        for item in steps:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                return StageResult(False, ErrorCode.BAD_STAGE.value, "each step must be [phase, stone]")
            phase, stone = int(item[0]), int(item[1])
            if isinstance(item[0], bool) or isinstance(item[1], bool):
                return StageResult(False, ErrorCode.BAD_STAGE.value, "phase and stone must be integers")
            if not 0 <= phase <= 15 or not 0 <= stone <= 4:
                return StageResult(False, ErrorCode.BAD_STAGE.value, "phase/stone out of range")
            if phase in seen:
                return StageResult(False, ErrorCode.BAD_STAGE.value, "a phase may appear at most once")
            seen.add(phase)
            normalized.append((phase, stone))
        canonical_glyph: str | None = None
        if glyph is not None:
            canonical_glyph = canonical_intent(glyph)
            known = {intent.value for intent in IntentGlyph}
            if canonical_glyph not in known:
                return StageResult(False, ErrorCode.BAD_GLYPH.value, f"unknown ritual {canonical_glyph!r}")
            if canonical_glyph not in self.legal_glyphs(seat):
                return StageResult(False, ErrorCode.UNAVAILABLE.value, "ritual is not currently legal")
        updates = self.stage_updates_window.get(seat, 0)
        if updates >= self.balance.circle.stage_max_updates_per_window:
            return StageResult(False, ErrorCode.BAD_STAGE.value, "stage edits are flooding this window")
        normalized.sort()
        self.staged_patterns[seat] = tuple(normalized)
        self.staged_glyphs[seat] = canonical_glyph
        self.stage_seats.add(seat)
        self.stage_updates_window[seat] = updates + 1
        return StageResult(True, steps=tuple(normalized), glyph=canonical_glyph)

    def draft_for(self, sender: int, recipient: int) -> dict[str, Any] | None:
        """Build one recipient's trust-filtered view of a staged pattern."""
        if not self._known_seat(sender) or not self._known_seat(recipient):
            return None
        sender_view = self._view(sender)
        recipient_view = self._view(recipient)
        if not sender_view.connected or not recipient_view.connected:
            return None
        steps = self.staged_patterns.get(sender)
        if steps is None:
            steps = self.active_patterns.get(sender, ())
        if sender == recipient:
            visibility = "full"
        else:
            weight = float(self.circle.matrix[sender][recipient])
            if weight >= self.balance.circle.draft_full_trust:
                visibility = "full"
            elif weight >= self.balance.circle.draft_rhythm_trust:
                visibility = "rhythm"
            else:
                visibility = "hidden"
        if visibility == "hidden":
            return draft_event(sender, self.window, "hidden", [], None)
        if visibility == "rhythm":
            return draft_event(
                sender, self.window, "rhythm", [(phase, None) for phase, _ in steps], None
            )
        return draft_event(
            sender, self.window, "full", list(steps), self.staged_glyphs.get(sender)
        )

    def _commit_bar(self) -> tuple[tuple[dict[str, Any], ...], tuple[tuple[int, dict[str, Any]], ...]]:
        """Commit connected patterns, ingest them, and execute armed rituals."""
        views = self._views()
        connected = {view.index for view in views if view.connected}
        for seat in sorted(connected):
            if seat not in self.stage_seats:
                continue
            active = self.staged_patterns.get(seat, ())
            self.active_patterns[seat] = active
            for phase, stone in active:
                self.analyzer.ingest(NoteEvent(seat=seat, stone=stone, beat_phase=phase))
        # Autonomous Trickster: counter-steps are ingested before close, so they
        # genuinely perturb this window's novelty and break Habit.
        self.auto_steps = ()
        self.auto_active = False
        if self._trickster_active():
            steps = self._trickster_steps()
            for phase, stone in steps:
                self.analyzer.ingest(NoteEvent(seat=6, stone=stone, beat_phase=phase))
            self.auto_steps = steps
            self.auto_active = True
        glyph_events: list[dict[str, Any]] = []
        rejects: list[tuple[int, dict[str, Any]]] = []
        for seat in sorted(connected):
            intent = self.staged_glyphs.get(seat)
            if intent is None:
                continue
            pattern = self.active_patterns.get(seat, ())
            unique: list[int] = []
            for _phase, stone in pattern:
                if stone not in unique:
                    unique.append(stone)
            base = (0, 2, 4, 1)
            while len(unique) < 4:
                unique.append(base[len(unique) % len(base)])
            tones = tuple(unique[:8])
            decision = self.submit_glyph(seat, intent, None, tones, None)
            if decision.accepted:
                glyph_events.append(
                    glyph_event(
                        seat,
                        decision.intent,
                        self._most_distressed(),
                        tones,
                        decision.effects,
                    )
                )
            else:
                rejects.append(
                    (
                        seat,
                        reject(
                            decision.code or ErrorCode.BAD_GLYPH.value,
                            decision.reason,
                            intent=decision.intent,
                        ),
                    )
                )
            self.staged_glyphs[seat] = None
        return tuple(glyph_events), tuple(rejects)

    # -- notes ----------------------------------------------------------
    def ingest_note(self, seat: int, stone: int, phase: int | None = None) -> NoteResult:
        """Stamp and ingest one note into the open window."""
        if not 0 <= int(seat) < 7:
            return NoteResult(False, ErrorCode.NOT_JOINED.value, "unknown seat")
        if not self._known_seat(seat) or not self._view(seat).connected:
            return NoteResult(False, ErrorCode.NOT_JOINED.value, "seat is not connected")
        if seat in self.stage_seats:
            return NoteResult(False, ErrorCode.BAD_STAGE.value, "seat uses the staged loop")
        if not 0 <= int(stone) <= 4:
            return NoteResult(False, ErrorCode.BAD_NOTE.value, "stone must be in 0..4")
        limit = self.balance.circle.max_notes_per_seat_per_window
        if self.notes_this_window.get(seat, 0) >= limit:
            return NoteResult(
                False,
                ErrorCode.NOTE_FLOOD.value,
                f"seat limited to {limit} notes per window",
            )
        server_phase = self.clock.phase
        beat_phase = server_phase
        snapped = False
        if phase is not None:
            width = self.clock.beats_per_window
            distance = abs(int(phase) - server_phase) % width
            distance = min(distance, width - distance)
            if distance <= self.config.phase_tolerance_beats:
                beat_phase = int(phase)
            else:
                snapped = True
        self.analyzer.ingest(
            NoteEvent(seat=seat, stone=int(stone), beat_phase=beat_phase)
        )
        self.notes_this_window[seat] = self.notes_this_window.get(seat, 0) + 1
        return NoteResult(True, None, "ok", beat_phase=beat_phase, snapped=snapped)

    # -- rituals --------------------------------------------------------
    def _proposal(
        self,
        seat: int,
        intent: str,
        target: str,
        tones: Sequence[int],
        attached: str | None,
    ) -> str:
        fields: dict[str, Any] = {
            "sender": self._seat_biome(seat),
            "target": target,
            "day": self.world.day_index,
            "loom_seed": [
                seat + 1,
                self.window % 250 + 2,
                (seat + self.window) % 250 + 3,
            ],
            "novelty": round(self.bloom, 6),
        }
        if attached is not None:
            fields["attached_tablet_hash"] = attached
        return json.dumps(
            {"symbol": intent, "tones": [int(tone) for tone in tones], "fields": fields},
            sort_keys=True,
            separators=(",", ":"),
        )

    def _available(self, intent: str, seat: int, target: str) -> tuple[bool, str]:
        """Server-side availability layered on top of GL-HONEST-06."""
        biomes = self.world.lattice.biomes
        threshold = self.balance.ecology.famine_threshold
        cliff = self.balance.ecology.allee_cliff
        if intent == IntentGlyph.OFFER_FEAST.value:
            surplus = self._biome(self._seat_biome(seat)).surplus
            if surplus < 0.15:  # frozen GL-HONEST-06 threshold
                return False, "GL-HONEST-06: surplus_food below 0.15."
            return True, "ok"
        if intent == IntentGlyph.WARN_DROUGHT.value:
            affected = [
                biome.name
                for biome in biomes
                if biome.surplus < threshold or biome.eco < cliff
            ]
            if not affected:
                return False, "no drought or ecological Allee cliff to warn about"
            if target not in affected:
                return False, f"{target} is not in distress"
            return True, "ok"
        if intent == IntentGlyph.REQUEST_BRIDGE.value:
            cut = self.world.trust.weakest_cut()[2]
            circle_cut = self.circle.weakest_cut()[2]
            if min(cut, circle_cut) >= self.balance.social.fiedler_cut_threshold:
                return False, "every Fiedler cut is above the bridge threshold"
            return True, "ok"
        if intent == IntentGlyph.CALL_MIRROR.value:
            if self.world.trust.schism_depth() <= 0.0:
                return False, "the village shows no asymmetric schism to mirror"
            return True, "ok"
        if intent == IntentGlyph.PROPOSE_COVENANT.value:
            if not self.is_wayeb():
                return False, "covenant proposals require an active Wayeb' window"
            pair = tuple(sorted(CLASH_PAIR))
            if pair in self.world.registry.synthesized:
                return False, "the clash pair is already a sacred covenant"
            if self.world.memes.clash_phi() < self.balance.covenant.clash_threshold:
                return False, "clash friction is below the covenant threshold"
            return True, "ok"
        if intent == IntentGlyph.GIFT_TABLET.value:
            if self.latest_hash is None:
                return False, "no sealed tablet is available to gift"
            return True, "ok"
        return False, f"unknown ritual {intent!r}"

    def legal_glyphs(self, seat: int) -> tuple[str, ...]:
        """The ritual icons this seat may light up right now (for M5)."""
        if not self._known_seat(seat) or not self._view(seat).connected:
            return ()
        limit = self.balance.circle.max_glyphs_per_seat_per_window
        if self.glyphs_this_window.get(seat, 0) >= limit:
            return ()
        target = self._most_distressed()
        available: list[str] = []
        for intent in IntentGlyph:
            ok, _reason = self._available(intent.value, seat, target)
            if ok:
                available.append(intent.value)
        return tuple(available)

    # -- clock ----------------------------------------------------------
    def advance_beats(self, beats: int = 1) -> tuple[DayOutcome, ...]:
        """Advance the counter and close every day window it crosses."""
        closed = self.clock.advance(beats)
        return tuple(self._close_window() for _ in range(closed))

    def submit_glyph(
        self,
        seat: int,
        intent: str,
        target: str | None,
        tones: Sequence[int],
        attached_tablet_hash: str | None,
    ) -> GlyphDecision:
        """Validate through GL-HONEST-06, then apply the next-day mutation."""
        canonical = canonical_intent(intent)
        if not self._known_seat(seat) or not self._view(seat).connected:
            return GlyphDecision(
                False, canonical, ErrorCode.NOT_JOINED.value, "seat is not connected"
            )
        limit = self.balance.circle.max_glyphs_per_seat_per_window
        if self.glyphs_this_window.get(seat, 0) >= limit:
            return GlyphDecision(
                False,
                canonical,
                ErrorCode.GLYPH_LIMIT.value,
                f"seat limited to {limit} rituals per window",
            )
        chosen_target = target or self._most_distressed()
        proposal = self._proposal(
            seat, canonical, chosen_target, tones, attached_tablet_hash
        )
        context = TruthContext(
            resource_level=self._biome(self._seat_biome(seat)).surplus,
            special_window=self.is_wayeb(),
            sealed_artifact=attached_tablet_hash is not None,
        )
        result = self._rules.validate(proposal, truth_context=context)
        if not result.ok:
            return GlyphDecision(
                False,
                canonical,
                result.code.value if result.code is not None else ErrorCode.HONESTY.value,
                result.reason,
            )
        if attached_tablet_hash is not None:
            try:
                self.archive.load(attached_tablet_hash)
            except (KeyError, ValueError):
                return GlyphDecision(
                    False,
                    canonical,
                    ErrorCode.UNAVAILABLE.value,
                    f"unknown sealed tablet {attached_tablet_hash!r}",
                )
        ok, reason = self._available(canonical, seat, chosen_target)
        if not ok:
            return GlyphDecision(False, canonical, ErrorCode.UNAVAILABLE.value, reason)

        effects: list[str] = []
        if canonical == IntentGlyph.OFFER_FEAST.value:
            self.pending.feast = True
            effects.append("feast")
        elif canonical == IntentGlyph.WARN_DROUGHT.value:
            self.pending.warning = (chosen_target, seat)
            effects.append("warning")
        elif canonical == IntentGlyph.REQUEST_BRIDGE.value:
            self.pending.bridge = True
            effects.append("bridge")
        elif canonical == IntentGlyph.CALL_MIRROR.value:
            self.pending.mirror = True
            effects.append("mirror")
        elif canonical == IntentGlyph.PROPOSE_COVENANT.value:
            self.pending.covenant = True
            effects.append("covenant")
        elif canonical == IntentGlyph.GIFT_TABLET.value:
            effects.append("gift")
        tag = SOFT_TABLET_TAGS.get(canonical)
        if tag is not None:
            self.glyph_tags_window.add(tag)
        self.glyph_intents_window.append(canonical)
        self.glyphs_this_window[seat] = self.glyphs_this_window.get(seat, 0) + 1
        return GlyphDecision(True, canonical, None, "ok", tuple(effects))

    # -- day close ------------------------------------------------------
    def _update_circle(self, metrics: WindowMetrics) -> None:
        """Apply one window's interlock healing, fracture and dominance friction."""
        matrix = [list(row) for row in self.circle.matrix]
        size = len(matrix)
        cfg = self.balance.circle
        if metrics.fracture:
            for i in range(size):
                for j in range(size):
                    if i != j:
                        matrix[i][j] = max(0.0, matrix[i][j] - cfg.fracture_trust_penalty)
        else:
            for interlock in metrics.interlocks:
                i, j = interlock.from_seat, interlock.to_seat
                add = cfg.interlock_trust_gain * interlock.weight
                matrix[i][j] = min(1.0, matrix[i][j] + add)
                matrix[j][i] = min(1.0, matrix[j][i] + add)
            if metrics.damping is not None:
                penalty = cfg.dominance_trust_penalty * metrics.damping.excess
                for other in range(size):
                    if other != metrics.damping.seat:
                        matrix[other][metrics.damping.seat] = max(
                            0.0, matrix[other][metrics.damping.seat] - penalty
                        )
        rows = tuple(
            tuple(
                0.0 if i == j else min(1.0, max(0.0, matrix[i][j]))
                for j in range(size)
            )
            for i in range(size)
        )
        self.circle = TrustGraph(names=self.circle.names, matrix=rows)

    def _topology(self, metrics: WindowMetrics) -> TopologyState:
        """Bridge the live circle plus Tier 2 world state into Tier 1."""
        views = self._views()
        names = tuple(sorted(view.name for view in views if view.connected and view.name))
        biomes = self.world.lattice.biomes
        mean_eco = sum(biome.eco for biome in biomes) / max(1, len(biomes))
        threshold = self.balance.ecology.famine_threshold
        famine = sum(1 for biome in biomes if biome.surplus < threshold) / max(
            1, len(biomes)
        )
        richest = min(biomes, key=lambda biome: (-biome.surplus, biome.name))
        weakest = self.circle.weakest_cut()
        phi = self.world.memes.clash_phi()
        wayeb = self.is_wayeb()
        snapshot = BiomeSnapshot(
            biome_name=richest.name,
            day_index=self.world.day_index,
            surplus_food=richest.surplus,
            is_wayeb=wayeb,
            tzolkin_label=tzolkin_label(self.world.day_index),
            agent_names=names,
            novelty_n=self.bloom,
            velocity_dn=self.velocity_dn,
            d_eff=self.last_d_eff,
            eco=mean_eco,
            trust_cut=weakest[2],
        )
        strain = max(
            1.0 - mean_eco,
            phi,
            metrics.normalized_dominance,
            1.0 if metrics.fracture else 0.0,
        )
        return snapshot_to_topology(
            snapshot,
            fiedler=self.world.trust.lam2(),
            mean_trust=self._circle_mean(),
            clash_phi=phi,
            famine_stress=famine,
            strain=strain,
        )

    def _motif(self, metrics: WindowMetrics) -> tuple[int, ...]:
        counts = metrics.stone_counts
        ordered = [stone for stone in sorted(range(5), key=lambda s: (-counts[s], s))
                   if counts[stone] > 0][:8]
        fallback = (0, 2, 4, 1)
        while len(ordered) < 4:
            ordered.append(fallback[len(ordered) % len(fallback)])
        return tuple(ordered)

    def _fire_tablet(
        self, connected_names: tuple[str, ...]
    ) -> tuple[ClayTablet | None, dict[str, Any] | None, str | None, str]:
        """Evaluate the Trecena gate and fire/seal at most one tablet per window."""
        window_key = self.world.day_index // HAAB_DAYS
        if self.last_tablet_window == window_key:
            return None, None, None, "already fired in this Wayeb' window"
        window = self.history[-TRECENA_DAYS:]
        if len(window) < TRECENA_DAYS:
            return None, None, None, "the Trecena window is not complete"
        conf = self.balance.concrescence
        n_series = [record.novelty for record in window]
        d_series = [record.d_eff for record in window]
        ok, reason = evaluate_trecena(
            n_series,
            d_series,
            min_positive_days=conf.trecena_min_positive_days,
            min_net_growth=conf.trecena_min_net_growth,
            min_d_eff=conf.trecena_min_d_eff,
        )
        if not ok:
            return None, None, None, reason

        biomes = self.world.lattice.biomes
        richest = min(biomes, key=lambda biome: (-biome.surplus, biome.name))
        snap = BiomeSnapshot(
            biome_name=richest.name,
            day_index=self.world.day_index,
            surplus_food=richest.surplus,
            is_wayeb=True,
            tzolkin_label=tzolkin_label(self.world.day_index),
            agent_names=connected_names,
            novelty_n=self.bloom,
            velocity_dn=self.velocity_dn,
            d_eff=self.last_d_eff,
            eco=sum(biome.eco for biome in biomes) / max(1, len(biomes)),
            trust_cut=self.circle.weakest_cut()[2],
        )
        legacy = [str(skill) for skill in self.legacy.get("preserved_skills", [])]
        window_skills = [skill for record in window for skill in record.skills]
        skills = tuple(sorted(set(legacy) | set(window_skills) | {"trecena_singing"}))
        covenant = SACRED_COVENANT_ID if self.world.registry.synthesized else None
        loom_seed = tuple(self.rng.randrange(256) for _ in range(3))
        positive_days = sum(
            1 for a, b in pairwise(n_series) if b > a
        )
        net_growth = n_series[-1] - n_series[0]
        try:
            tablet = fire_clay_tablet(
                snap=snap,
                novelty_n=self.bloom,
                velocity_dn=self.velocity_dn,
                d_eff=self.last_d_eff,
                loom_seed=loom_seed,
                motif_tones=self._motif(self.last_metrics),
                covenant_id=covenant,
                preserved_skills=skills,
                epoch_title=f"{window[0].tzolkin} Trecena",
                epoch_verse=(
                    f"{sum(r.interlocks for r in window)} answers, "
                    f"{sum(r.reliefs for r in window)} hearths, "
                    f"{len(connected_names)} voices."
                ),
            )
        except ValueError as exc:  # the Kiln Gate refused a weak day
            return None, None, str(exc), reason

        valid, fold, grid = verify_and_render_tablet(tablet)
        parent = self.latest_hash
        self.archive.seal(tablet, room_id=self.room_id, parent_hash=parent)
        self.latest_hash = tablet.tablet_hash
        self.last_tablet_window = window_key
        event = {
            "t": "tablet",
            "room_id": self.room_id,
            "tablet": asdict(tablet),
            "fold": fold,
            "grid": grid,
            "verified": valid,
            "parent_hash": parent,
            "trecena": {
                "start_day": window[0].day,
                "end_day": window[-1].day,
                "positive_days": positive_days,
                "net_growth": round(net_growth, 6),
                "mean_d_eff": round(sum(d_series) / len(d_series), 6),
            },
        }
        return tablet, event, None, "ok"

    def _close_window(self) -> DayOutcome:
        """Close one ritual window and advance exactly one world day."""
        views = self._views()
        glyph_events, stage_rejects = self._commit_bar()
        metrics = self.analyzer.close()
        self._update_circle(metrics)
        conf = self.balance.concrescence
        previous = self.bloom
        self.bloom = (
            conf.ema_alpha * self._potency(metrics)
            + (1.0 - conf.ema_alpha) * previous
        )
        self.velocity_dn = self.bloom - previous
        self.last_metrics = metrics
        self.last_d_eff = participation_ratio(self._pillars(metrics))

        pending = self.pending
        events: list[dict[str, Any]] = []
        self.last_warnings = []
        if pending.warning is not None:
            target, warner = pending.warning
            matrix = [list(row) for row in self.circle.matrix]
            gain = self.balance.circle.warn_trust_gain
            for view in views:
                if view.connected and view.biome == target and view.index != warner:
                    matrix[view.index][warner] = min(
                        1.0, matrix[view.index][warner] + gain
                    )
            self.circle = TrustGraph(
                self.circle.names, tuple(tuple(row) for row in matrix)
            )
            self.last_warnings = [target]
            events.append(self._event("warning", biome=target, seat=warner))
        if pending.bridge:
            left, right, weight = self.world.trust.weakest_cut()
            lifted = min(1.0, weight + self.balance.circle.bridge_gain)
            self.world.trust = self.world.trust.with_edge(left, right, lifted)
            events.append(
                self._event("bridge", left=left, right=right, weight=round(lifted, 6))
            )
        if pending.mirror:
            best: tuple[float, str, str, float] | None = None
            names = self.world.trust.names
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    low = self.world.trust.matrix[i][j]
                    high = self.world.trust.matrix[j][i]
                    gap = abs(low - high)
                    if best is None or gap > best[0]:
                        best = (gap, names[i], names[j], max(low, high))
            if best is not None and best[0] > 0.0:
                self.world.trust = self.world.trust.with_edge(best[1], best[2], best[3])
                events.append(
                    self._event(
                        "mirror", left=best[1], right=best[2], gap=round(best[0], 6)
                    )
                )
        if pending.covenant:
            self.world.registry = self.world.registry.synthesize(*CLASH_PAIR)
            events.append(
                self._event("covenant", left=CLASH_PAIR[0], right=CLASH_PAIR[1])
            )

        feast_arg = None if self.config.ambient_feasts else bool(pending.feast)
        self.world.step_day(feast=feast_arg)
        relief_events = [
            text for text in self.world.lattice.events if text.startswith("relief")
        ]
        self.reliefs_window = len(relief_events)
        if pending.feast:
            events.append(self._event("feast"))
        if metrics.fracture:
            events.append(
                self._event(
                    "fracture",
                    density=round(metrics.beat_density, 6),
                    collisions=metrics.collisions,
                )
            )
        if metrics.damping is not None:
            events.append(
                self._event(
                    "damping",
                    seat=metrics.damping.seat,
                    gain=round(metrics.damping.gain, 6),
                )
            )
        for text in relief_events:
            events.append(self._event("relief", text=text))

        connected_names = tuple(
            sorted(view.name for view in views if view.connected and view.name)
        )
        record = DayRecord(
            day=self.world.day_index,
            novelty=self.bloom,
            d_eff=self.last_d_eff,
            tzolkin=tzolkin_label(self.world.day_index),
            wayeb=self.is_wayeb(),
            interlocks=metrics.interlock_count,
            reliefs=self.reliefs_window,
            skills=tuple(sorted(self.glyph_tags_window)),
            glyphs=tuple(self.glyph_intents_window),
        )
        self.history.append(record)
        self.history = self.history[-TRECENA_DAYS:]

        tablet: ClayTablet | None = None
        tablet_event: dict[str, Any] | None = None
        tablet_error: str | None = None
        self.last_gate = None
        if self.is_wayeb() and len(self.history) == TRECENA_DAYS:
            tablet, tablet_event, tablet_error, reason = self._fire_tablet(
                connected_names
            )
            self.last_gate = reason

        topology = self._topology(metrics)
        decision = self._controller.decide(topology)
        self.last_decision = decision
        self.events = events
        self.pending = PendingEffects()
        self.notes_this_window.clear()
        self.stage_updates_window.clear()
        self.glyphs_this_window.clear()
        self.glyph_tags_window.clear()
        self.glyph_intents_window.clear()

        outcome_state = self.state()
        return DayOutcome(
            day=self.world.day_index,
            state=outcome_state,
            metrics=metrics,
            topology=topology,
            decision=decision,
            tablet=tablet,
            tablet_event=tablet_event,
            tablet_error=tablet_error,
            gate=self.last_gate,
            events=tuple(events),
            glyph_events=glyph_events,
            stage_rejects=stage_rejects,
        )

    # -- wire state -----------------------------------------------------
    @staticmethod
    def _round(value: float) -> float:
        return round(float(value), 6)

    def _world_mean(self) -> float:
        matrix = self.world.trust.symmetrized()
        count = len(matrix)
        if count < 2:
            return 0.0
        total = sum(
            matrix[i][j] for i in range(count) for j in range(count) if i != j
        )
        return total / (count * (count - 1))

    def state(self) -> dict[str, Any]:
        """The compact world-state snapshot broadcast to the circle."""
        views = self._views()
        auto_steps = (
            self.auto_steps
            if self.auto_steps and not self._view(6).connected
            else ()
        )
        metrics = self.last_metrics
        decision = self.last_decision
        if decision is None:
            decision = self._controller.decide(self._topology(metrics))
        circle_weakest = self.circle.weakest_cut()
        world_weakest = self.world.trust.weakest_cut()
        names = self.circle.names
        edges = [
            [names[i], names[j], self._round(0.5 * (
                self.circle.matrix[i][j] + self.circle.matrix[j][i]
            ))]
            for i in range(len(names))
            for j in range(i + 1, len(names))
        ]
        live = self.analyzer.metrics()
        damping = metrics.damping
        biomes = [
            {
                "name": biome.name,
                "eco": self._round(biome.eco),
                "surplus": self._round(biome.surplus),
                "famine": biome.surplus < self.balance.ecology.famine_threshold,
            }
            for biome in self.world.lattice.biomes
        ]
        seats = [
            {
                "seat": view.index,
                "name": view.name,
                "biome": view.biome,
                "role": view.role,
                "connected": view.connected,
                "notes": (
                    len(auto_steps)
                    if auto_steps and view.index == 6
                    else (
                        len(self.active_patterns.get(view.index, ()))
                        if view.index in self.stage_seats
                        else self.notes_this_window.get(view.index, 0)
                    )
                ),
                "legal": list(self.legal_glyphs(view.index)),
            }
            for view in views
        ]
        score = [
            [view.index, phase, stone]
            for view in views
            if view.connected
            for phase, stone in sorted(self.active_patterns.get(view.index, ()))
        ]
        score.extend([[6, phase, stone] for phase, stone in auto_steps])
        return {
            "t": "state",
            "v": 1,
            "room_id": self.room_id,
            "stage_present": self.stage_present,
            "day": self.world.day_index,
            "beat": self.beat,
            "window": self.window,
            "wayeb": self.is_wayeb(),
            "tzolkin": tzolkin_label(self.world.day_index),
            "trecena": {
                "start_day": None if not self.history else self.history[0].day,
                "days": len(self.history),
                "gate": self.last_gate,
            },
            "biomes": biomes,
            "seats": seats,
            "score": score,
            "trust": {
                "circle": {
                    "mean": self._round(self._circle_mean()),
                    "lam2": self._round(self.circle.lam2()),
                    "weakest": [
                        circle_weakest[0],
                        circle_weakest[1],
                        self._round(circle_weakest[2]),
                    ],
                    "edges": edges,
                },
                "world": {
                    "mean": self._round(self._world_mean()),
                    "lam2": self._round(self.world.trust.lam2()),
                    "weakest": [
                        world_weakest[0],
                        world_weakest[1],
                        self._round(world_weakest[2]),
                    ],
                    "schism": self._round(self.world.trust.schism_depth()),
                },
            },
            "alpha": {
                "regime": decision.regime.value,
                "alpha": self._round(decision.alpha),
            },
            "circle": {
                "bloom": self._round(self.bloom),
                "novelty": self._round(self.bloom),
                "velocity": self._round(self.velocity_dn),
                "d_eff": self._round(self.last_d_eff),
                "phase_coherence": self._round(metrics.phase_coherence),
                "turn_taking_balance": self._round(metrics.turn_taking_balance),
                "dominance": self._round(metrics.dominance),
                "dominant_seat": metrics.dominant_seat,
                "motif_entropy": self._round(metrics.motif_entropy),
                "interlocks": metrics.interlock_count,
                "fracture": metrics.fracture,
                "habit": metrics.habit,
                "damping": None
                if damping is None
                else {
                    "seat": damping.seat,
                    "gain": self._round(damping.gain),
                    "excess": self._round(damping.excess),
                },
            },
            "live": {
                "notes": live.notes,
                "interlocks": live.interlock_count,
                "fracture": live.fracture,
            },
            "warnings": list(self.last_warnings),
            "events": list(self.events),
            "archive": {
                "tablets": self.archive.count(self.room_id),
                "latest": self.latest_hash,
                "legacy": self.legacy,
            },
            "memes": self._meme_summary(),
            "ancestor": self._ancestor(),
        }


__all__ = [
    "SACRED_COVENANT_ID",
    "SEAT_NAMES",
    "DayOutcome",
    "DayRecord",
    "GlyphDecision",
    "NoteResult",
    "PendingEffects",
    "RoomSession",
    "StageResult",
]
