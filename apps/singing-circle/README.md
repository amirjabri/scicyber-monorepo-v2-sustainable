# apps/singing-circle (Tier 3 — V1 Daykeeper World, ported)

The **Singing Circle**: a wordless, seven-seat ritual — the V1 Daykeeper World
hub (`world/`), its native Vulkan TV stage (`stage/`) and the Daykeeper glyph
protocol (`daykeeper/`), ported from the V1 monorepo with byte-parity invariants
preserved.

## Layout

```text
apps/singing-circle/
├── PROTOCOL.md                 # wire protocol v1 (verbatim V1)
├── configs/balance_v1.yaml     # frozen balance preset (verbatim V1)
├── web/{index.html,manifest.json,icon.svg}   # verbatim V1 client (SHA-256 pinned)
├── src/singing_circle/
│   ├── world/                  # hub: wire, rooms, session, analyzer, archive, server, cli
│   ├── stage/                  # native wgpu stage: uniforms, lexicon UBO, net, glass_box, shaders/
│   ├── daykeeper/              # Daykeeper Tier-0 protocol: intents, clay tablets, 16x16 loom
│   └── _engine/                # vendored V1 Tier-1/Tier-2 simulation (parity; see below)
└── tests/                      # V1 unit/stage/web/WS suites ported to unittest
```

## Invariants pinned by tests

* `WIRE_VERSION == 1` (`world/wire.py` and the `<script id="protocol">` block in `web/index.html`)
* `web/index.html`, `web/manifest.json`, `web/icon.svg` are **byte-identical** to V1 (SHA-256 asserted)
* `STAGE_UNIFORM_BYTES == 112` (seven `vec4<f32>` std140 rows)
* `UBO_TOTAL_BYTES == 2880` (64 B globals + 16×48 B glyphs + 32×48 B bridges + 8×64 B myths)
* `seat_0` in `world/rooms.py` `SEAT_LAYOUT` is a playable `river_clay` valley seat
  (the ceremony contracts in Tier 2 `shamanic_engine.ceremony` use `ENVIRONMENT_SEAT = 0`;
  see that module's docstring — the world never feeds `circle7_preset()` into room seats)

## Dependencies

Base install is `glyphlang`, `scicyber`, `shamanic-engine` only. Runtime stacks
are optional extras:

```bash
pip install -e "apps/singing-circle"               # base (world logic, daykeeper, tests)
pip install -e "apps/singing-circle[server]"       # fastapi + uvicorn + websockets (hub)
pip install -e "apps/singing-circle[stage]"        # wgpu + rendercanvas + glfw + numpy (native TV stage)
pip install -e "apps/singing-circle[audio]"        # sounddevice (PipeWire monitor FFT)
pip install -e "apps/singing-circle[all]"          # everything
```

`make check` runs headlessly: the `wgpu` tests skip unless the stage extra is
installed and the `fastapi.testclient` WS/web tests skip unless the server extra
is installed.

## Run

```bash
# hub + web client (needs [server])
uvicorn singing_circle.world.server:app --host 127.0.0.1 --port 8000
#   http://127.0.0.1:8000/?room=night          seven-seat phone client
#   http://127.0.0.1:8000/?room=night&mode=stage   TV / observer stage view

# native 4K Vulkan stage (needs [stage], optionally [audio])
singing-stage --url ws://127.0.0.1:8000/ws/room/night --fullscreen --spores 262144

# offline demos (pure stdlib)
PYTHONPATH=apps/singing-circle/src python3 -m singing_circle.world.cli.demo_m1
PYTHONPATH=apps/singing-circle/src python3 -m singing_circle.stage.glass_box --scenario hocket --steps 8
```

## Vendored V1 engine (`_engine/`)

`_engine/scicyber` and `_engine/tribe` are the V1 Tier-1/Tier-2 modules the
world and stage actually import (controller/harness, world runner, lattice,
meme ecology, trust, oral archive, glyph grammar, ritual engine and synthetic
scenarios). They are vendored so `WIRE_VERSION == 1`, the session math and the
2,880-byte UBO values stay exact; re-binding them onto the V2 Tier 1/2 APIs is
deferred to a follow-up. The only shared Tier 2 dependency is
`shamanic_engine.ceremony` (ritual phases, seat roles, `SeatSignal`,
`HecdeTelemetry`, `PerceptualFrame`, `CeremonyArc*`, `participation_ratio`) and
`glyphlang.canonical_sha256`. PyYAML is replaced by a pure-stdlib subset loader
in `_engine/tribe/config.py`, so the app imports without third-party packages.

Import rule: never import from a sibling app (`apps/dialectic-lab`).

