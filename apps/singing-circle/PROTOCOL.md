# Daykeeper World — Wire Protocol (v1)

The hub speaks JSON text frames. One socket carries both the fast note fan-out
and the compact world-state snapshots; Milestone 5's `MeshTransport` seam wraps
this protocol without duplicating any physics.

Endpoint: `ws://<host>/ws/room/<room_id>` (room ids: `[a-z0-9][a-z0-9_-]{0,31}`).

## Client → server

| frame | fields | notes |
|---|---|---|
| `join` | `name` (1–64 chars), `seat_token` (optional), `observer` (optional bool, default `false`), `v` (optional, 1) | must be the first frame; an observer allocates no seat |
| `note` | `stone` 0–4, `phase` 0–15 optional | phase is a hint; the server snaps it within ±1 beat |
| `glyph` | `intent`, `tones` (4–8 ints 0–4), `target` optional, `attached_tablet_hash` optional | `seal_covenant` is accepted as an alias for `propose_covenant` |
| `stage` | `steps` (≤8 `[[phase, stone]]` pairs, unique phase 0–15, stone 0–4), `glyph` optional/null | a full next-bar loop pattern; `bad_stage` for invalid shape/duplicates/cap |
| `leave` | — | frees the seat immediately and invalidates its token |
| `ping` | — | answered with `pong` |
| `reset` | — | host only; closes every socket and replaces the room |

## Server → client

| frame | fields |
|---|---|
| `welcome` | `v`, `room_id`, `seat` (null for observers), `seat_token` (null for observers), `name`, `biome`, `role`, `reconnected`, `observer` |
| `state` | `v`, `room_id`, `stage_present`, `day`, `beat`, `window`, `wayeb`, `tzolkin`, `trecena`, `biomes`, `seats`, `score`, `trust`, `alpha`, `circle`, `live`, `warnings`, `events`, `archive`, `memes`, `ancestor` |
| `note` | `seat`, `stone`, `beat_phase`, `window`, `snapped` (server-stamped) |
| `glyph` | `seat`, `intent`, `target`, `tones`, `accepted`, `effects` |
| `draft` | `seat`, `window`, `visibility` (`full`/`rhythm`/`hidden`), `steps`, `glyph` | a trust-filtered staged preview; rhythm steps have `null` stones; hidden sends `[]` |
| `reject` | `code`, `reason`, optional `intent` (structured feedback) |
| `tablet` | `room_id`, `tablet` (sealed `ClayTablet`), `fold`, `grid` (16×16), `verified`, `parent_hash`, `trecena` |
| `error` | `code`, `reason` |
| `bye` | `reason` (`replaced`, `left`, `reset`) |
| `pong` | — |

### `state` highlights

```json
{
  "stage_present": false,
  "trecena": {"start_day": 349, "days": 1, "gate": null},
  "seats": [{"seat": 0, "name": "Uma", "biome": "river_clay", "role": "valley",
             "connected": true, "notes": 2,
             "legal": ["offer_feast", "warn_drought"]}],
  "trust": {"circle": {"mean": 0.62, "lam2": 1.167, "weakest": ["seat_0", "seat_2", 0.55],
                       "edges": [["seat_0", "seat_1", 0.60]]},
            "world": {"mean": 0.55, "lam2": 1.333, "weakest": ["Ix", "Wren", 0.49],
                      "schism": 0.0}},
  "alpha": {"regime": "metastable", "alpha": 0.85},
  "circle": {"bloom": 0.472, "novelty": 0.472, "velocity": 0.021, "d_eff": 3.907,
             "phase_coherence": 0.833, "turn_taking_balance": 1.0,
             "dominance": 0.333, "dominant_seat": 0, "motif_entropy": 0.97,
             "interlocks": 5, "fracture": false, "habit": false, "damping": null},
  "score": [[0, 0, 3], [0, 4, 1]],
  "archive": {"tablets": 0, "latest": null, "legacy": {"preserved_skills": []}},
  "memes": {"clash": 0.42, "harmony": 0.0,
            "norms": [0.2, 0.2, 0.2, 0.2, 0.2], "covenants": 0},
  "ancestor": null
}
```

### Error codes

`bad_join`, `room_full`, `not_joined`, `bad_note`, `note_flood`, `glyph_limit`,
`bad_glyph`, `bad_stage`, `malformed`, `honesty` (GL-HONEST-06), `symbol`, `motif`,
`unavailable`, `too_large`, `unknown_type`, `reset_denied`, `observer_readonly`,
`internal`.

## HTTP

* `GET /health` — status, version, protocol and every room's day/connect/tablet counts.
* `GET /api/tablets?room_id=&hash=` — archived tablet records (lineage chain when `hash` is given).
* `POST /api/rooms/{room_id}/tick?beats=n` — manual beat advance, only when the server runs with `manual_clock=True` (tests/demo). Returns the closed day snapshots and any tablet envelopes, and broadcasts the same frames.

## M5 client conformance (non-normative)

`apps/daykeeper-world/web/index.html` speaks this protocol verbatim; `WIRE_VERSION`
stays **1**. The document is served at `GET /`, with `GET /manifest.json` and
`GET /icon.svg` for the PWA shell. The client validates `?room=` itself, rewrites
a clean room into the URL, keeps the room id in `localStorage` and a per-tab
`seat_token` in `sessionStorage`.

| client frame | client behaviour |
|---|---|
| `join` | sent once on socket open, with the stored token; the generated name is the only display text |
| `note` | local sound and ripple first, then `{stone, phase}`; the server echo is suppressed and counted once |
| `glyph` | only when legal; sends only `{intent, tones}` (4 base tones + up to 4 recent stones); the server chooses `target` |
| `leave` | explicit Leave only; `pagehide` keeps the seat recoverable for the grace window |
| `ping` | every 20 s while joined; RTT is shown in the optional drawer |
| `reset` | host-only, hold-to-confirm; the client rejoins once after `bye(reset)` |

| server frame | client reaction |
|---|---|
| `welcome` | seat, biome, role and token; promotes from solo; a transient close keeps retrying and promotes back on the next welcome |
| `state` | slate HUD + HTML/SVG dock + server-state canvas + drawer; audio tier/filter; `circle.damping.gain` per seat |
| `note` | valley timbre by source biome, pan by seat angle, 1–4-beat answer flare |
| `glyph` | target-biome flare and an intent motif; locked icons stay honest |
| `reject` | soft thud and unlock; never raw text on the play surface |
| `tablet` | gong, then the verified 16×16 grid and chronicle overlay after the tail fades |
| `error` / `bye` | drawer status; transient closes keep the socket retrying; fatal codes or bye fall back to honest solo without error spam |
| `pong` | latency only |

The regime dot, 13-segment Trecena pill, five SVG ritual seals, five carved
stone pads, entry veil, right-side drawer and sealed tablet card are HTML/SVG.
The canvas is a server-state view. The reference prototype's local world,
companion echo, quick-drought/sandbox triggers and seat switching are
deliberately not ported. `heartbeat_hz` is local audio art (`82 -> 38 Hz`)
synchronized to the server beat; it never changes the wire.

### M5.2 live-room presence fixes (non-normative)

A `join`, `leave` or valid-token replacement is serialized under the room lock
and broadcasts the resulting `state` to every socket in the room, not only to
the joining client. The reconnect path replaces the old socket; the old
socket's finalizer may release the seat only while it is still the registered
owner, so it can never unregister or disconnect the new peer. The wire fields
are unchanged (`WIRE_VERSION` stays **1**). The telemetry drawer's read-only
**Circle Voices** roster and the measured HUD/dock clear zone are presentation
only; they do not add client-chosen world state.

### M5.3 staged-loop additions (non-normative)

`stage` is the authoritative 16-step sequencer frame. The server stores a
per-seat `staged` buffer and, at every beat 15 -> 0, unconditionally copies it to
`active` for connected stage-mode seats, ingests the active steps into the
analyzer once, re-runs GL-HONEST-06 for any armed glyph, and broadcasts the new
`state.score`. Patterns persist across bars until replaced or cleared.

A recipient receives a `draft` built from `trust.circle.matrix[sender][recipient]`:
full at `>= draft_full_trust` (0.60), rhythm-only at `>= draft_rhythm_trust`
(0.35), and an empty hidden frame below it. `state.score` is the committed,
unfiltered active loop. Stage-mode seats reject legacy `note` frames with
`bad_stage`. The wire version remains **1**.

### M5.4 sensory-integration additions (non-normative)

Two additive read-only `state` paths expose the final backend subsystems. The
wire version remains **1**; there are no new frames and no client-chosen world
state.

* **`memes`** — compact meme-ecology telemetry from Tier 2:
  `{"clash": 0..1, "harmony": 0..1, "norms": [five biome-averaged frequencies],
  "covenants": <count of synthesised norm pairs>}`. `clash` is normalised
  `MemeState.clash_phi()`; `harmony` is normalised `MemeState.harmony_phi()`, so
  it is `0` until a *Wayeb'* `propose_covenant` ratchets the clash pair to its
  sacred value and rises afterwards. The client maps `clash` to an angular
  chromatic split between fractal octaves and a micro-detune, and `harmony` to
  overtone warmth; a covenant increment snaps the octaves into phase-lock with a
  brief golden/indigo bloom.
* **`ancestor`** — `null` on Generation I (an empty room archive). On Generation
  II+ it is `{"generation": 1 + <room tablet count>, "digest": <sealed
  tablet_hash>, "motif": [...], "grid": [[16 rows of 16 ints]]}` taken from the
  room's most recent sealed `ClayTablet` (`verify_and_render_tablet`). The client
  draws the `grid` verbatim at low alpha inside the deepest fractal octave and
  biases *Wayeb'* shimmer accents toward `motif` tones.
* **Autonomous Seat 6** — when no human holds Seat 6 and the previous closed bar
  was a genuine `habit` (controller regime plus analyzer motif monotony) or a
  single seat exceeded `trickster_dominance_threshold`, the server injects
  `2..3` deterministic syncopated counter-steps into the open gaps of the bar,
  ingests them into the analyzer, and publishes them as `[6, phase, stone]` rows
  in `state.score`. The client lights Seat 6's trickster orb and shows a
  read-only `(auto)` row in the Circle Voices roster. A human taking Seat 6
  removes the autonomous rows on the very next broadcast.

### M5.5 Hearth / stage mode (non-normative)

`join` gains an optional boolean `observer`. An observer is a **zero-seat**
connection: the server never calls `Room.join`, never allocates Seats `0..6`,
and never changes `connected` counts, the trust matrix, dominance or the
Autonomous Seat 6 occupancy. Its `welcome` carries `seat: null`,
`seat_token: null` and `observer: true`, and the server ensures the room session
exists so a TV can boot an empty room with the temple/ancestor snapshot. The
production pump still skips rooms with no connected player, so the clock only
advances once a player joins.

Observers receive the shared `state`, `note`, `glyph` and `tablet` broadcasts,
but every `draft` fan-out is addressed to player seats only; low-trust staged
previews therefore stay private until the bar commits. `stage`, `note`, `glyph`
and `reset` from an observer are refused with `reject` /
`observer_readonly` without mutating session state. `state.stage_present` is
transport metadata derived from whether at least one observer socket is
registered; it flips `false -> true` / `true -> false` under the room lock and
fans out a fresh `state` only on the real presence edge (two observers remain
`true` when one disconnects).

The client activates stage mode with `?mode=stage`, sends `observer: true`,
never stores a `seat_token`, hides the tactile dock, expands the canvas radius
for 16:9 displays and ignores `draft` frames as defence in depth. On player
phones, a `stage_present` false -> true transition auto-selects **Controller
Audio** (score loop, heartbeat, drones, chimes and *Wayeb'* shimmer suppressed;
local stone-brush previews retained); a manual HUD choice overrides the
handoff, and stage mode itself always starts in Full Ensemble with a two-state
FULL/MUTED control. All of this is client presentation: `WIRE_VERSION` stays
**1** and there are no new frame types.
