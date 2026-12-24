# `scicyber-monorepo-v2-sustainable` — Frozen Architecture Guide

`scicyber-monorepo-v2-sustainable` is a **local-first neuro-symbolic control architecture** governed by one constitutional rule: **neural models propose; deterministic mathematics admits; humans ratify.**

It couples an un-bribable pure-Python ecological and anti-dominator kernel (`core/`, Tiers 0-2) with a steered local thinking model (`Ouro-1.4B-Thinking`), a lightweight continuous world model (`StateJEPA`), a 2,880-byte deterministic visual-language transceiver (`glyph_lexicon.wgsl`), and an offline Wake-Sleep tuning loop (`tools/dream_cycle.py`) running strictly behind human ratification.

---

## 1. Constitutional Principles & Invariants

1. **Shaman vs. Priest Boundary:** Live LLMs, `StateJEPA`, and offline Dream loops hold *advisory* authority only. They can propose analogies, schedules, or ritual parameter tweaks, never modify `DT-CBF` safety floors, zero-sum `FlowLedger` conservation, cryptographic verification, or held-out evaluators (`D_out`).
2. **Pure-Stdlib Core (`core/`, Tiers 0-2):** Enforced by `tools/ast_lint.py`. Zero third-party imports, zero I/O, zero `random`, zero salted Python `hash()`. Every digest, geometric seed, and tie-breaker uses `canonical_sha256`.
3. **Dual-Seed Determinism:** Every core and app suite must pass identically under `PYTHONHASHSEED=0` and `PYTHONHASHSEED=random`.
4. **Tier 3 App Isolation:** Sibling apps (`apps/singing-circle`, `apps/dialectic-lab`, planned `apps/microgrid`, `apps/sovereign-cell`) never cross-import each other. They communicate strictly through Tier 0-2 contracts, `JsonlCassettePort` traces, `WIRE_VERSION = 1`, and the pinned 2,880-byte UBO.

---

## 2. Four-Tier Monorepo Structure

| Tier & Package | Responsibility | Core Modules & Primitives | Dependency Rule |
|---|---|---|---|
| **Tier 0** `core/tier0_glyphlang` | Immutable truth, identity, and epistemic schemas | `canonical_sha256`, RFC 8032 `verify_ed25519`, `AnalogicalGlyph`, `GL-HONEST-06`, `IntentGlyph`, `ClayTablet`, `ActorReasoningProfile`, `MultiAxisSteeringSchedule`, `LatentLoopTelemetry` | Pure Python stdlib only |
| **Tier 1** `core/tier1_scicyber` | Ecological control theory, anti-dominator topology, steering math | `dt_cbf.py` (`project_dt_cbf_vector`), `substrate_dynamics.py` (`0.22 K` floor + `0.38 K -> 0.62 K` hysteresis fallow lock), `kula.py` (`Tr(W^3)` 3-cycles), `step_signed_kuramoto()`, `swarm_steering.py`, exact-integer `FlowLedger`, `TrustGraph`, `prestige.py`, `unmaking.py` | Tier 0 + stdlib only |
| **Tier 2** `core/tier2_shamanic_harness` | Multi-scale orchestration, recursion, ports, and visual IR | `ShamanicOrchestrator`, `select_governance_regime()`, `KintsugiRepairTracker`, `ceremony.py`, `recursive_cell.py` (`SwarmCell` + `ConcernAccumulator`), `mirror_curve.py`, `lexicon_projection.py`, `latent_geometry.py` (`LatentGeometryPort`), `ProposalPort`, `SandboxGatePort`, `JsonlCassettePort` | Tiers 0-1 + stdlib only |
| **Tier 3** `apps/*` | Live I/O, GPU inference, shaders, sensors, human UI | `apps/singing-circle` (FastAPI/WS, Canvas2D/WebAudio, 4-pass Vulkan `wgpu` stage); `apps/dialectic-lab` (`OuroPyTorchLoopPort`, `StateJEPA`, steering cartridges, async dual-rate worker); future `apps/microgrid` & `apps/sovereign-cell` | Tiers 0-2 + external libs; zero cross-app imports |

### Recursive Self-Similarity Across Scales (`max_depth = 2`)
- **Scale 0 (Single `Ouro` Turn):** Loops 1-2 diverge under cartridge steering; Loops 3-4 lock at `0.0` to converge cleanly into schema; `LatentLoopTelemetry` monitors contraction.
- **Scale 1 (Local Cell, 3-5 Cartridges / 7 Seats):** Two-mode `DIVERGENT` (`r_dwell = 2`, evaluators muted) -> `CONVERGENT` (local mapping audit) governed by signed Kuramoto coupling and `GL-HONEST-06`.
- **Scale 2 (Federated Bioregion / Multi-App):** Autonomous cells sync offline via signed `ClayTablet` CRDT merges and leaky-integrator `ConcernAccumulator` states (`NOMINAL` / `CONCERN` / `BREACH`).

---

## 3. End-to-End Closed-Loop Runtime Dataflow

1. **Sense & Compress Rolling Telemetry (Fast Sync Loop):** Domain events enter a rolling window producing compact state vectors (`SubstrateState`, Kuramoto `r`, `kula_circulation_ratio`, FTLE, ruptures, parse failures, hesitation/stress indices). Pushed onto a bounded `maxsize=1` queue so slow GPU calls never stall the live clock.
2. **Latent Geometry Assessment & Pre-Screening (`StateJEPA`):** Lightweight ~1-5M parameter world model (`SIGReg` + asymmetric IQE/MRN quasimetric head) computes 1-step surprise `||P(z_{t-1}, a_{t-1}) - E(s_t)||_2` (fed into `ConcernAccumulator`) and ranks candidate interventions by directed temporal cost `d_psi(z_hat, z_healthy)` before invoking `Ouro`.
3. **Steered Recurrent Proposals (`Ouro-1.4B-Thinking`):** A single resident FP16 instance hot-swaps 4 cognitive-operator cartridges (`partnership_linking`, `regenerative_substrate`, `archaic_analogist`, `dominator_redteam`) on Loops 1-2 only, locking Loops 3-4 to `0.0`. Thinking traces (`<think>...</think>`) are split and archived before JSON parsing; non-contracting loops (`loop_contraction_log_ratio >= 0.0`) are clamped locally.
4. **Hard Admissibility Filtering (Frozen `core/`):** Proposals clear `GL-HONEST-06` (explicit mappings + falsifiers), `DT-CBF` + hysteresis fallow locks, and `SandboxGatePort`. Rejections return structured counterexamples into bounded search retries; exhausted budgets fall back to deterministic baseline behavior.
5. **Visual-Language Projection (2,880 B UBO):** Tier 2 `project_analogical_lexicon()` compiles verified graphs, `LatentLoopTelemetry`, `mirror_curve` unity, `StateJEPA` coordinates, and `ClayTablet` lineage into `LexiconProjection`; Tier 3 `pack_projection_ubo()` streams 2,880 bytes to `glyph_lexicon.wgsl` + `kene_sim.wgsl`.
6. **Cassette Logging & Sacred Unmaking:** Full turn traces append to `JsonlCassettePort`. Epoch boundaries invoke `seal_and_erode_epoch()` (demurrage, trust inertia erosion, seasonal leadership rotation, and hash-chained `ClayTablet` minting).

---

## 4. Hardware-Bound Local Runtime Stack

| Environment | Hardware | Runtime Stack & Pinning | Role |
|---|---|---|---|
| `.venv` | AMD RX Vega 64 (`gfx900`, 8 GB HBM) | System Python + `wgpu` (Vulkan/RADV), FastAPI, `httpx`, `sounddevice` | `make check`, room WebSocket server, 4-pass native Vulkan stage |
| `.venv-ouro` | Single Vega 64 (8 GB) or Dual Vega 64 (16 GB HBM, 32 GB RAM) | `torch==2.7.0+rocm6.3`, `transformers==4.54.1` (`<4.56.0`), `trust_remote_code=True`, **`torch.float16`**, `use_cache=False`, `total_ut_steps=4`, `early_exit_threshold=1.0`, `temperature=1.0`, `top_p=0.7` | Resident `ByteDance/Ouro-1.4B-Thinking` (~3.2 GB VRAM) + `StateJEPA` (< 200 MB VRAM) + `wgpu` concurrently; step up to `Ouro-2.6B-Thinking` on dual Vega 64 |
| Optional Sidecar | Vega 64 (Vulkan) | `llama.cpp` Vulkan (`--control-vector-scaled`, GBNF) | Fast single-pass peer (`Qwen3-4B`/`8B` Q4) for baselines |
| Edge Auditor | Pixel 10 Pro (16 GB RAM) | Local `Gemma 4` over `adb forward` (`OpenAICompatProposalPort`) | Cross-lineage Convergent-mode verifier |
| Heavy REM Proposer | Dual-Vega + 32 GB RAM workstation | Offloaded `Qwen4-35B-A3B` or human/Cline review | Proposes deeper Python harness edits from morning SIM digests |
| Physical Edge | ESP32 + LoRa + sensors/relays | FreeRTOS deterministic telemetry & interlocks | Streams real watts/environment; retains safe offline fallback |

---

## 5. Wake-Sleep RSI & 4-Stage Graduation Ladder

Offline self-improvement optimizes **only** the mutable ritual surface (`cartridges/active_manifest.json`) while keeping `core/`, `make check`, and held-out `D_out` strictly read-only:

1. **Wake:** Live sessions log full traces to `JsonlCassettePort` with zero self-edits.
2. **NREM Consolidation:** Clusters recurring failures + high `StateJEPA` surprise by causal root cause into `D_in` and records all attempts—including **failed edits**—into `sweeps/sim_archive/ledger.jsonl` (SIM).
3. **REM Dreaming (`git worktree`):** Proposes 2-3 narrow manifest patches + synthetic edge-case attacks via `dominator_redteam`.
4. **Frozen Replay & Pareto Selection:** Evaluates `make check` + `D_in` + `D_out`; preserves branching Pareto stepping stones; prunes bloated rules via Sacred Unmaking.
5. **Physical & Community Graduation:**
   - **Stage 1:** Offline cassette & digital-twin replay (`D_in` + `D_out`).
   - **Stage 2:** Benchtop Hardware-in-the-Loop (HIL) solar/LiFePO4/ESP32 test bench.
   - **Stage 3:** Shadow Mode (7-14 days live telemetry, zero actuation, counterfactual logs).
   - **Stage 4:** Local economy stops at **Advisory Mode** (human-ratified diffs + `ClayTablet` proofs); microgrid runs behind `Proposer -> DT-CBF -> Priority Shedding -> Hardware BMS/Inverter Cutoffs`.
