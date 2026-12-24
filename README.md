# scicyber-monorepo (V2 Sustainable Shamanic Core)

A 4-tier, local-first multi-agent coordination monorepo whose pure-stdlib deterministic core (`core/`, Tiers 0-2) supports single-device audiovisual games, offline P2P tribal games, heterogeneous steered LLM swarms, and mobile polycentric economies on one shared kernel.

## Architecture (Strict Downward Flow)

```text
core/                               # ONE SHARED HARNESS (100% pure Python stdlib, deterministic, zero IO)
├── tier0_glyphlang/                # Canonical SHA-256, strict RFC 8032 Ed25519, causal EventId, SignedEventEnvelope,
│                                   # ClayTablet, AnalogicalGlyph (GL-HONEST-06), ActorReasoningProfile, loop contracts
├── tier1_scicyber/                 # Scalar + vector DT-CBF, Kula ratio, geodesic HECDE/FTLE, Kuramoto oscillators,
│                                   # substrate_dynamics (carrying capacity + hysteresis taboos), swarm_steering
└── tier2_shamanic_harness/         # Opaque ActorId + Roster (with circle7_preset), exact-integer FlowLedger,
                                    # TrustGraph, Kintsugi, Sacred Unmaking, regimes (seasonal switching),
                                    # prestige (hxaro circulation), orchestrator (bounded claims, hxaro pooling,
                                    # Kula routing pressure, renewal), CRDT merge_states(), SignerPort, HarnessRunner[D]

apps/                               # TIER 3: ISOLATED GAMES & APPS (Zero cross-app imports)
├── singing-circle/                 # V1 drop-in target using circle7_preset() (WIRE_VERSION=1 preserved)
└── dialectic-lab/                  # Multi-axis OuroPyTorchLoopPort, PixelGemmaPort, JSONL CassettePort, sandbox

tools/                              # AST boundary linter, 1,000-epoch sustainability bench, contrastive pair & cvec tools
```

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
make check      # AST lint + dual-seed deterministic tests (PYTHONHASHSEED=0 & random)
make bench      # 1,000-epoch adversarial benchmark: 4 architectures (baselines, ablation, shamanic core)
                # with identical mega-droughts/defector wave and taboo/scarcity coverage gates
```

## Architecture & Vibe-Coding Docs

* [`AGENTS.md`](AGENTS.md) — persistent vibe-coding constitution, tier law and the pre-commit verification gate (mirrored in `.clinerules`).
* [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — frozen 4-tier architecture guide and runtime dataflow.
* [`docs/LEXICON_UBO_SPEC.md`](docs/LEXICON_UBO_SPEC.md) — 2,880-byte visual-language UBO and procedural grammar spec.
* [`docs/FALSIFICATION_PROTOCOL.md`](docs/FALSIFICATION_PROTOCOL.md) — empirical falsification protocol.
