"""Static audit of the single-file M5 client: seam, contract, no CDNs."""

from __future__ import annotations

import unittest
import shutil
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from singing_circle.world.wire import (
    WIRE_VERSION,
    ErrorCode,
    Glyph,
    Join,
    Leave,
    Note,
    Ping,
    Reset,
    Stage,
    bye,
    draft_event,
    error,
    glyph_event,
    note_event,
    pong,
    reject,
    welcome,
)
from singing_circle.daykeeper.loom import select_loom_fold
from singing_circle.daykeeper.protocol import IntentGlyph
from singing_circle._engine.tribe import load_balance_config

ROOT = Path(__file__).resolve().parents[1]

APP = ROOT

INDEX = APP / "web" / "index.html"

MANIFEST = APP / "web" / "manifest.json"

ICON = APP / "web" / "icon.svg"

def _text() -> str:
    return INDEX.read_text(encoding="utf-8")

def _protocol() -> dict[str, object]:
    match = re.search(
        r'<script type="application/json" id="protocol">(.*?)</script>',
        _text(),
        re.DOTALL,
    )
    assert match is not None, "the protocol contract block is missing"
    payload: dict[str, object] = json.loads(match.group(1))
    return payload

class _Audit(HTMLParser):
    """Collect tags, resource URLs and script bodies from the single file."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[tuple[str, dict[str, str]]] = []
        self.script_texts: list[str] = []
        self._script: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, {key: value or "" for key, value in attrs}))
        if tag == "script":
            self._script = []

    def handle_data(self, data: str) -> None:
        if self._script is not None:
            self._script.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._script is not None:
            self.script_texts.append("".join(self._script))
            self._script = None

def _server_frame_types() -> set[str]:
    frames = [
        welcome("r", 0, "tok", "Uma", "river_clay", "valley"),
        note_event(0, 0, 0, 0, False),
        glyph_event(0, "offer_feast", "river_clay", (0, 2, 4, 2), ("feast",)),
        draft_event(0, 0, "hidden", [], None),
        reject("bad_note", "x"),
        error("malformed", "x"),
        bye("left"),
        pong(),
    ]
    return {str(frame["t"]) for frame in frames} | {"state", "tablet"}

ICARO_BASELINE = 155_793

def _scan_javascript(source: str) -> list[str]:
    """Balance brackets outside strings, templates, comments and regex literals."""
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    errors: list[str] = []
    prev = ""
    index = 0
    while index < len(source):
        char = source[index]
        nxt = source[index + 1] if index + 1 < len(source) else ""
        if char in "\"'`":
            quote = char
            index += 1
            while index < len(source):
                current = source[index]
                if current == "\\":
                    index += 2
                    continue
                if current == quote:
                    index += 1
                    break
                index += 1
            prev = "str"
            continue
        if char == "/" and nxt == "/":
            newline = source.find("\n", index)
            index = len(source) if newline < 0 else newline + 1
            continue
        if char == "/" and nxt == "*":
            close = source.find("*/", index + 2)
            index = len(source) if close < 0 else close + 2
            continue
        if char == "/" and (prev == "" or prev in "=([{!,:;?&|+-*%<>~^"):
            index += 1
            in_class = False
            while index < len(source):
                current = source[index]
                if current == "\\":
                    index += 2
                    continue
                if current == "[":
                    in_class = True
                elif current == "]":
                    in_class = False
                elif current == "/" and not in_class:
                    index += 1
                    break
                elif current == "\n":
                    errors.append("unterminated regex literal")
                    break
                index += 1
            while index < len(source) and source[index].isalpha():
                index += 1
            prev = "regex"
            continue
        if char in "([{":
            stack.append(char)
        elif char in ")]}":
            if not stack or stack[-1] != pairs[char]:
                errors.append(f"unbalanced {char} at {index}")
            else:
                stack.pop()
        if not char.isspace():
            prev = char
        index += 1
    if stack:
        errors.append(f"unclosed delimiters: {''.join(stack)}")
    return errors

class TestPortedWebClientPy(unittest.TestCase):
    def test_index_is_present_and_mobile_ready(self) -> None:
        text = _text()
        assert '<canvas id="stage"' in text
        assert 'name="viewport"' in text
        assert "viewport-fit=cover" in text
        assert "100dvh" in text
        assert "touch-action: none" in text
        assert "user-select: none" in text
        assert "Math.min(window.devicePixelRatio, 2)" in text
        assert "visualViewport" in text

    def test_scripts_are_sibling_blocks_with_no_nested_tags(self) -> None:
        text = _text()
        assert text.lower().count("<script") == 2
        assert text.lower().count("</script>") == 2

        audit = _Audit()
        audit.feed(text)
        scripts = [(tag, attrs) for tag, attrs in audit.tags if tag == "script"]
        assert len(scripts) == 2
        assert scripts[0][1].get("type") == "application/json"
        assert scripts[0][1].get("id") == "protocol"
        assert "src" not in scripts[0][1]
        assert "src" not in scripts[1][1]
        assert len(audit.script_texts) == 2
        assert "<script" not in audit.script_texts[0].lower()
        assert "<script" not in audit.script_texts[1].lower()

        protocol_at = text.index('<script type="application/json" id="protocol">')
        main_at = text.index("<script>", protocol_at + 1)
        assert protocol_at < main_at

    def test_no_external_resources_or_executable_script_src(self) -> None:
        text = _text()
        audit = _Audit()
        audit.feed(text)
        for tag, attrs in audit.tags:
            if tag not in {"script", "link", "img", "source", "iframe", "object", "embed"}:
                continue
            for key in ("src", "href", "data"):
                value = attrs.get(key)
                if value is None:
                    continue
                assert not value.startswith(("http://", "https://", "//")), (tag, value)
        assert "http://" not in text
        assert "https://" not in text
        assert "@import" not in text
        assert "url(http" not in text
        assert "<audio" not in text.lower()

    def test_no_text_chat_surfaces(self) -> None:
        lowered = _text().lower()
        for needle in (
            "<input",
            "<textarea",
            "contenteditable",
            "prompt(",
            "alert(",
            "confirm(",
        ):
            assert needle not in lowered, needle

    def test_transport_seam_and_single_socket_constructor(self) -> None:
        text = _text()
        assert "class MeshTransport" in text
        assert "class WebSocketTransport extends MeshTransport" in text
        assert "class SoloPracticeTransport extends MeshTransport" in text
        assert text.count("new WebSocket(") == 1

        start = text.index("class WebSocketTransport")
        end = text.index("class SoloPracticeTransport")
        assert "new WebSocket(" in text[start:end]
        for method in ("connect(", "send(", "close(", "on("):
            assert method in text

    def test_protocol_block_matches_python_wire(self) -> None:
        protocol = _protocol()
        assert protocol["wire_version"] == WIRE_VERSION == 1

        clients = {cls.__name__.lower() for cls in (Join, Note, Glyph, Stage, Leave, Ping, Reset)}
        assert set(protocol["client_frames"]) == clients  # type: ignore[arg-type]
        assert set(protocol["server_frames"]) == _server_frame_types()  # type: ignore[arg-type]
        assert set(protocol["error_codes"]) == {  # type: ignore[arg-type]
            code.value for code in ErrorCode
        }
        assert set(protocol["intents"]) == {  # type: ignore[arg-type]
            intent.value for intent in IntentGlyph
        }

    def test_protocol_block_matches_protocol_md(self) -> None:
        markdown = (APP / "PROTOCOL.md").read_text(encoding="utf-8")
        client_part = markdown.split("## Client → server", 1)[1].split(
            "## Server → client", 1
        )[0]
        server_part = markdown.split("## Server → client", 1)[1].split(
            "### `state` highlights", 1
        )[0]
        client_rows = re.findall(r"^\| `([a-z_]+)`", client_part, re.MULTILINE)
        server_rows = re.findall(r"^\| `([a-z_]+)`", server_part, re.MULTILINE)

        protocol = _protocol()
        assert set(client_rows) == set(protocol["client_frames"])  # type: ignore[arg-type]
        assert set(server_rows) == set(protocol["server_frames"])  # type: ignore[arg-type]

    def test_fold_thresholds_match_tier0_loom(self) -> None:
        thresholds = _protocol()["fold_thresholds"]
        assert thresholds == [0.40, 0.70, 0.85]

        def fold(value: float) -> int:
            if value < thresholds[0]:  # type: ignore[index, operator]
                return 2
            if value < thresholds[1]:  # type: ignore[index, operator]
                return 4
            if value < thresholds[2]:  # type: ignore[index, operator]
                return 8
            return 12

        for value in (0.0, 0.3999, 0.40, 0.6999, 0.70, 0.8499, 0.85, 1.0):
            assert fold(value) == select_loom_fold(value)

    def test_pentatonic_scale_matches_gdd(self) -> None:
        assert _protocol()["pentatonic_midi"] == [62, 64, 67, 69, 71]

    def test_glyph_motifs_fit_the_wire_motif_bounds(self) -> None:
        protocol = _protocol()
        motifs = protocol["glyph_motifs"]
        assert isinstance(motifs, dict)
        assert set(motifs) == {
            "offer_feast",
            "warn_drought",
            "request_bridge",
            "call_mirror",
            "propose_covenant",
        }
        for intent, motif in motifs.items():
            assert len(motif) == 4, intent
            assert all(0 <= int(tone) <= 4 for tone in motif), intent
        assert 4 + int(protocol["glyph_motif_tail_max"]) <= 8  # type: ignore[arg-type]

    def test_interlock_and_audio_tiers_match_gdd(self) -> None:
        protocol = _protocol()
        assert protocol["interlock_gap"] == [1, 4]
        assert protocol["interlock_grace"] == 1
        assert protocol["audio_tiers"] == [0.35, 0.55, 0.75]
        assert protocol["filter_hz"] == [320, 3400]

    def test_audio_is_procedural_and_has_no_media_files(self) -> None:
        text = _text()
        for needle in (
            "AudioContext",
            "createOscillator",
            "createDelay",
            "createStereoPanner",
            "navigator.wakeLock",
            ".resume()",
        ):
            assert needle in text, needle
        lowered = text.lower()
        for suffix in (".mp3", ".wav", ".ogg", ".m4a", ".aac", "<audio", "new audio("):
            assert suffix not in lowered, suffix

    def test_manifest_and_icon_are_self_contained(self) -> None:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        assert manifest["display"] == "standalone"
        assert manifest["start_url"] in {"./", "/"}
        assert manifest["scope"] in {"./", "/"}
        assert manifest["background_color"].startswith("#")
        assert manifest["theme_color"].startswith("#")
        assert manifest["icons"]
        assert manifest["icons"][0]["src"].endswith("icon.svg")

        icon = ICON.read_text(encoding="utf-8")
        body = icon.replace('xmlns="http://www.w3.org/2000/svg"', "")
        assert icon.lstrip().startswith("<svg")
        assert "http://" not in body
        assert "https://" not in body
        assert "href=" not in icon
        assert "<image" not in icon
        assert "<script" not in icon

    def test_guardrails_for_file_scheme_beat_clamp_and_damping(self) -> None:
        text = _text()
        assert 'location.protocol !== "file:"' in text
        assert "history.replaceState" in text
        assert "const dt = Math.max(0, now - this.at);" in text
        assert "applyDamping" in text
        assert "voiceGain(seat)" in text
        assert "mixBus" not in text

    def test_index_under_size_cap(self) -> None:
        size = len(_text().encode("utf-8"))
        assert 8 * 1024 < size < 160 * 1024

    def test_note_cap_matches_balance_config(self) -> None:
        config = load_balance_config(ROOT / "configs" / "balance_v1.yaml")
        assert _protocol()["note_cap"] == config.circle.max_notes_per_seat_per_window

    def test_readme_uses_importable_uvicorn_target(self) -> None:
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        assert "singing_circle.world.server:app" in text
        assert "singing_circle.world.server.app:app" not in text

    def test_tactile_html_dock_is_server_gated(self) -> None:
        text = _text()
        audit = _Audit()
        audit.feed(text)
        buttons = [(tag, attrs) for tag, attrs in audit.tags if tag == "button"]
        stones = [a for _t, a in buttons if "stone-pad" in a.get("class", "").split()]
        glyphs = [a for _t, a in buttons if "glyph-btn" in a.get("class", "").split()]
        assert len(stones) == 5
        assert {a.get("data-idx") for a in stones} == {"0", "1", "2", "3", "4"}
        assert {a.get("data-key") for a in stones} == {"a", "s", "d", "f", "g"}
        assert len(glyphs) == 5
        assert {a.get("data-intent") for a in glyphs} == {
            "offer_feast",
            "warn_drought",
            "request_bridge",
            "call_mirror",
            "propose_covenant",
        }
        for a in glyphs:
            assert "locked" in a.get("class", "").split()
            assert "available" not in a.get("class", "").split()
        for needle in ("drawInstrument", "hitStone", "hitGlyph"):
            assert needle not in text, needle

    def test_no_local_world_simulation_or_sandbox_cheats(self) -> None:
        text = _text()
        forbidden = (
            "btnQuickDrought",
            "sbDrought",
            "sbFracture",
            "sbWayeb",
            "sbKiln",
            "btnNextGen",
            "advanceDay",
            "executeFeast",
            "computeFiedler",
            "scheduleCompanionEcho",
            "triggerKilnFiring",
            "resetForNextGen",
            "triggerRitual",
            "state.valleys",
            "state.playerSeat",
            "SPOILAGE_RATE",
            "ALLEE_CLIFF",
            "DAY_SECONDS",
        )
        for needle in forbidden:
            assert needle not in text, needle

    def test_heartbeat_and_reference_voice_recipes(self) -> None:
        protocol = _protocol()
        assert protocol["heartbeat_hz"] == [82, 38]
        text = _text()
        assert "playHeartbeat" in text
        assert "VOICE_RECIPES" in text
        for key in ("river_clay", "brine_flats", "oak_ridge", "trickster"):
            assert key in text
        for marker in ("2.01", "3.98", "0.52", "1.5"):
            assert marker in text

    def test_own_note_echo_is_not_double_counted(self) -> None:
        text = _text()
        start = text.index("  onNote(frame) {")
        end = text.index("  findAnswer(", start)
        body = text[start:end]
        assert body.count("this.bumpNotes(seat, 1);") == 1
        assert "if (!consumed) this.bumpNotes(seat, 1);" in body
        assert "if (sent) this.bumpNotes" in text

    def test_stage_frame_does_not_guess_target(self) -> None:
        text = _text()
        assert "target: this.mostDistressed()" not in text
        assert 'this.transport.send({ t: "stage", steps, glyph: this.armedGlyph })' in text

    def test_transient_close_keeps_socket_retrying(self) -> None:
        text = _text()
        assert "keepSocket: true" in text
        assert 'ws.close("fallback")' not in text
        assert "scheduleReconnect" in text

    def test_telemetry_drawer_has_a_read_only_circle_voices_roster(self) -> None:
        text = _text()
        assert 'id="t-roster"' in text
        assert 'id="t-roster-count"' in text
        assert "Circle Voices" in text
        assert "updateRoster" in text
        assert "this.roster.replaceChildren" in text
        assert "this.app.notesFor(seat.seat)" in text
        assert "(you)" in text
        assert "<input" not in text.lower()

    def test_canvas_layout_measures_actual_hud_and_dock_heights(self) -> None:
        text = _text()
        assert "resizeCanvas" in text
        assert "getBoundingClientRect" in text
        assert '".top-hud"' in text
        assert '".bottom-dock"' in text
        assert "this.renderer.resizeCanvas" in text
        start = text.index("  resizeCanvas() {")
        end = text.index("  setState(", start)
        body = text[start:end]
        assert ".top-hud" in body and ".bottom-dock" in body
        assert "getBoundingClientRect" in body
        assert "dockTop" in body and "topBound" in body

    def test_incoming_peer_note_threads_previous_speaker_and_updates_roster(self) -> None:
        text = _text()
        start = text.index("  onNote(frame) {")
        end = text.index("  findAnswer(", start)
        body = text[start:end]
        assert body.count("this.bumpNotes(seat, 1);") == 1
        assert "this.countPeerNote(seat);" in body
        assert "this.renderer.flare(previous.seat, seat" in body
        assert "this.telemetry.updateRoster(this.state);" in body

    def test_connected_seat_presence_is_unmistakable(self) -> None:
        text = _text()
        start = text.index("StageRenderer.prototype.drawSeats")
        end = text.index("function radiusFromPulse", start)
        body = text[start:end]
        assert "isSelf" in body
        assert "role === \"trickster\"" in body
        assert "setLineDash" in body
        assert "outer presence halo" in body.lower() or "presence" in body.lower()

    def test_m53_stage_draft_score_and_horizon_contracts(self) -> None:
        text = _text()
        protocol = _protocol()
        assert "stage" in protocol["client_frames"]
        assert "draft" in protocol["server_frames"]
        assert "score" in protocol["state_paths"]
        assert "bad_stage" in protocol["error_codes"]
        for marker in (
            "normaliseDraft", "hitHorizon", "drawFractal", "drawHorizon",
            "stagedSteps", "armedGlyph", "clearBar", "STONE_RGB", "scheduleScore",
            "barStart", "this.renderer.tablet",
        ):
            assert marker in text, marker
        assert 'id="clearBar"' in text
        assert text.count('class="glyph-btn') == 5
        assert "drawInstrument" not in text and "hitStone" not in text and "hitGlyph" not in text

    def test_m53_scheduler_uses_absolute_bar_phase(self) -> None:
        text = _text()
        assert "const when = barStart + phase * step;" in text
        assert "barStart" in text and "16 * step" in text
        assert "ctx.currentTime" in text
        assert "0.12" in text
        assert "D = clamp(Math.round(dEff), 1, 4)" in text
        assert "R0 = R_h / rho" in text

    def test_m54_sensory_state_paths_and_rendering(self) -> None:
        text = _text()
        protocol = _protocol()
        paths = protocol["state_paths"]
        assert isinstance(paths, list)
        for key in (
            "memes.clash",
            "memes.harmony",
            "memes.norms",
            "memes.covenants",
            "ancestor",
        ):
            assert key in paths, key
        assert protocol["micro_detune_cents"] == 6
        for marker in (
            "state.memes",
            "memes.clash",
            "harmony",
            "detuneCents",
            "ancestor",
            "drawFractal",
            "(auto)",
            "rosterRow",
            "playShimmer",
            "phaseSplit",
        ):
            assert marker in text, marker
        # Reduced motion zeroes the clash split and the covenant bloom.
        assert "const split = REDUCED ? 0 : clash" in text
        assert "const covenantLive = !REDUCED" in text
        # The ancestor grid is drawn verbatim inside the deepest octave (k = D).
        assert "k === D && state.ancestor" in text
        assert "clamp(r * 1.4, 18, R_h * 0.46)" in text
        # Clash -> micro-detune is scaled by the protocol cap.
        assert "PROTOCOL.micro_detune_cents" in text
        # (auto) is derived client-side: empty Seat 6 plus seat-6 score rows.
        assert "!seatSix.connected" in text
        assert "this.score.has(6)" in text

    def test_protocol_md_documents_memes_and_ancestor(self) -> None:
        markdown = (APP / "PROTOCOL.md").read_text(encoding="utf-8")
        assert "memes" in markdown
        assert "ancestor" in markdown
        assert "WIRE_VERSION` stays **1**" in markdown

    def test_m55_stage_mode_contract(self) -> None:
        text = _text()
        protocol = _protocol()
        assert "mode=stage" in text
        assert "stage-mode" in text
        assert "stage_present" in protocol["state_paths"]  # type: ignore[operator]
        assert "observer_readonly" in protocol["error_codes"]  # type: ignore[operator]
        assert "join.observer = true" in text
        assert 'id="stageBadge"' in text
        assert "stage-badge" in text
        assert ".stage-mode .bottom-dock" in text
        assert "pointer-events: none" in text
        assert "<input" not in text.lower()
        start = text.index("  onDraft(frame) {")
        end = text.index("  onState(frame) {", start)
        assert "if (STAGE) return;" in text[start:end]
        assert "body.stage-mode #btnMute" not in text
        assert 'this.muted = !STAGE && storageGet(localStorage, "daykeeper.muted") === "1";' in text
        start = text.index("  cycleAudio() {")
        end = text.index("  audioMode() {", start)
        assert "if (STAGE)" in text[start:end]

    def test_m55_controller_audio_gates(self) -> None:
        text = _text()
        for marker in (
            "setController",
            "this.controller",
            "audioOverride",
            "cycleAudio",
            "stage_present",
            "audioTag",
            "CTRL",
            "MUTED",
            "setGate",
        ):
            assert marker in text, marker

        start = text.index("  scheduleTick() {")
        end = text.index("  playHeartbeat(", start)
        assert "if (this.controller) return;" in text[start:end]

        start = text.index("  playNote(stone, seat, biome, role, isLocal, when = null) {")
        end = text.index("  spark(", start)
        body = text[start:end]
        assert "if (!isLocal && this.controller) return;" in body

        start = text.index("  playInterlock(")
        end = text.index("  gdd(", start)
        assert "if (this.controller) return;" in text[start:end]

        start = text.index("  playRitual(type) {")
        end = text.index("  playGlyph(", start)
        assert "this.controller" in text[start:end]

        start = text.index("  fracture() {")
        end = text.index("  noise(", start)
        assert "if (this.controller) return;" in text[start:end]

        assert (
            "playLocal(stone) { this.playNote(stone, this.mySeat, this.myBiome, this.myRole, true); }"
            in text
        )
        assert "this.drone.setGate(!this.controller);" in text
        assert "mixBus" not in text

    def test_m55_index_size_headroom(self) -> None:
        size = len(_text().encode("utf-8"))
        assert 8 * 1024 < size <= 159_500, size

    def test_m55b_master_headroom_and_just_intonation(self) -> None:
        text = _text()
        assert "this.masterComp = this.ctx.createDynamicsCompressor();" in text
        for value in (
            "this.masterComp.threshold.value = -14;",
            "this.masterComp.knee.value = 12;",
            "this.masterComp.ratio.value = 4;",
            "this.masterComp.attack.value = 0.008;",
            "this.masterComp.release.value = 0.18;",
            "this.master.connect(this.masterComp);",
            "this.masterComp.connect(this.ctx.destination);",
        ):
            assert value in text, value
        assert "this.limiter" not in text
        assert "mixBus" not in text
        assert "applyDamping" in text and "voiceGain(seat)" in text
        for ratio in ("16/15", "9/8", "6/5", "5/4", "4/3", "45/32", "3/2", "8/5", "5/3", "9/5", "15/8"):
            assert ratio in text, ratio
        assert "JI12" in text and "stoneHz(stone)" in text
        assert "d=m-PROTOCOL.pentatonic_midi[0]" in text
        assert "Math.pow(2,o)*JI12[s]" in text
        assert "(0.65 * this.harmony + 0.35 * (this.dEff - 1) / 3) * (1 - 0.7 * this.clash)" in text
        assert "const pitch = this.stoneHz(index);" in text
        assert (
            "playLocal(stone) { this.playNote(stone, this.mySeat, this.myBiome, this.myRole, true); }"
            in text
        )

    def test_m55b_shacapa_leaf_rattle(self) -> None:
        text = _text()
        for marker in (
            "initIcaro(){",
            "playShacapa(){",
            ".35*v+.65",
            "(p&3)===0",
            "(p&1)===1",
            "2400",
            "4600",
            "4800",
            "3000",
            "?2.6:3.2",
            "start+.007",
            "%0.36",
            "(((p*7)%11)-5)/1000",
            "if(this.controller||this.muted||!this.leafBuf||!this.shacAmt||!this.ctx)return;",
            "g.connect(this.reverb.input);",
            "tail.connect(this.master);",
        ):
            assert marker in text, marker

    def test_m55b_vocal_formants_and_theta_anti_leak(self) -> None:
        text = _text()
        for marker in (
            "FORMANTS",
            "[300,870]",
            "[320,750]",
            "[730,1090]",
            "[280,2250]",
            "b1.Q.value=5.5",
            "b2.Q.value=7.5",
            "sg.gain.value=.28",
            "tg.gain.value=.72",
            "g2.gain.value=.65",
            "new Float32Array(7)",
            "-5,5",
            "now+.075",
            "dur>=0.42",
            "b*.94",
            "5.2",
            "gateIcaro",
            "thetaF",
            "thetaA",
            "4.5",
            "6.8",
            "Math.round(5.5/",
            "gateIcaro(!this.controller && !this.muted)",
            "vg.connect(saw.detune);",
            "vg.connect(tri.detune);",
            "this.vib.disconnect(vg)",
            "this.vib.disconnect(voice.vib);",
            "this.stoneHz(i)*0.5",
            "isLocal, when);",
        ):
            assert marker in text, marker
        assert "v=clamp((k*.75+.25*a)*3,0,3)" in text
        assert "Math.min(2,Math.floor(v))" in text
        assert "const st=Math.max(20," in text

    def test_m55b_size_budget(self) -> None:
        size = len(_text().encode("utf-8"))
        assert size <= ICARO_BASELINE + 3_000, size
        assert size <= 159_500, size

    def test_m55_main_script_parses_cleanly(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        audit = _Audit()
        audit.feed(_text())
        script = audit.script_texts[1]
        assert _scan_javascript(script) == []
        node = shutil.which("node")
        if node is None:
            return
        path = tmp_path / "client.js"
        path.write_text(script, encoding="utf-8")
        proc = subprocess.run(
            [node, "--check", str(path)], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, proc.stderr


if __name__ == "__main__":
    unittest.main()
