# Shamanic Harness Vibe-Coding Constitution (`scicyber-monorepo-v2-sustainable`)

**Scope Freeze Tag:** Baseline `v2.3-singing-circle-ported` (`19650a5`) -> Target `v2.8-wake-sleep-dream-cycle`
**Scope Policy:** Architecture is FROZEN. No new subsystems, external ML backbones, or spec expansions until Phases 1-5 close the live Vega 64 loop and record empirical cassette metrics.

## 1. Non-Negotiable Architecture Law
**Neural models propose; deterministic mathematics admits; humans ratify.**
Neither LLMs (`Ouro-Thinking`), steering vectors, `StateJEPA` world models, nor offline Dream loops may ever directly mutate physical actuators, ledger conservation, `DT-CBF` safety floors, or test evaluators.

## 2. Tier & Dependency Boundaries (Enforced by `tools/ast_lint.py`)
- `core/tier0_glyphlang`: Pure Python stdlib ONLY. Zero third-party imports, zero disk/network I/O, zero `random`, zero Python `hash()`. All digests, tie-breakers, and visual seeds must use `glyphlang.canonical_sha256`.
- `core/tier1_scicyber`: Depends ONLY on Tier 0 + stdlib.
- `core/tier2_shamanic_harness`: Depends ONLY on Tiers 0-1 + stdlib. All GPU/ML integrations (`Ouro`, `StateJEPA`, `wgpu`) must cross Tier 2 via pure-stdlib Protocol ports returning plain frozen dataclasses / finite floats.
- `apps/*` (Tier 3): May use PyTorch, `wgpu`, FastAPI, SQLite, hardware drivers. **ZERO cross-imports between sibling apps** (`apps/dialectic-lab` MUST NOT import `apps/singing-circle`, and vice versa).

## 3. Pinned Binary & Wire Contracts
- Preserve `WIRE_VERSION = 1` and `UBO_TOTAL_BYTES == 2880` (`<720f`, 16-byte `vec4` aligned: 64 B globals, 16x48 B glyphs, 32x48 B bridges, 8x64 B myths).
- Never break V1 `pack_lexicon_ubo(cue)` or `apps/singing-circle/tests/test_port_invariants.py`.
- Epistemic honesty law: Any `GL-HONEST-06` failure MUST cap visual `solidity <= 0.25` and raise `jitter_amp`. Non-finite telemetry (`NaN`/`inf`) coerces safely to `solidity = 0.0, jitter_amp = 1.0`.
- Cultural boundary: Extract mathematical/semiotic operators only (monolinear mirror curves, 5-stroke procedural SDFs, spatialized arcs, base-plus-modifier fusion). Never copy sacred Indigenous emblems verbatim.

## 4. Hardware & Virtualenv Separation (AMD RX Vega 64 `gfx900`)
- `.venv`: Pure core + `apps/singing-circle[all]` + `httpx` (Vulkan `wgpu`, FastAPI). Never install PyTorch here.
- `.venv-ouro`: PyTorch ROCm 6.3 (`torch==2.7.0` from `https://download.pytorch.org/whl/rocm6.3`), `transformers==4.54.1` (strictly `<4.56.0`), `accelerate`, `safetensors`, plus editable `core/*` and `apps/dialectic-lab`.
- On `gfx900`: ALWAYS load `Ouro-*-Thinking` in **`torch.float16`** (NEVER `bfloat16` or `torch_dtype="auto"`), with `use_cache=False`, `trust_remote_code=True`, `total_ut_steps=4`, `early_exit_threshold=1.0`, `temperature=1.0`, `top_p=0.7`. Preserve FP32 RoPE buffers if casting causes NaNs.
- Steering hooks MUST inject ONLY on Loops 1-2 (`current_ut in (0, 1)`) and lock Loops 3-4 (`current_ut in (2, 3)`) strictly to `0.0`.
- `StateJEPA` (`SIGReg` + IQE/MRN quasimetric) runs strictly in FP32 for numerical stability (< 200 MB VRAM) and stays strictly advisory.

## 5. Mandatory Verification Gate Before Every Commit
1. Create a dedicated feature branch off `main` (`feat/<phase>`).
2. Run dual-seed verification:
   - `PYTHONHASHSEED=0 make check`
   - `PYTHONHASHSEED=random make check`
   - When touching `wgpu`/shaders, run `PYTHON=.venv/bin/python make check` so Vulkan shader compilation tests execute live.
3. Confirm `tools/ast_lint.py` passes with zero warnings and `git diff` leaves frozen core invariants intact.
4. Never merge to `main` automatically; stop and report test totals, metrics, and `git diff --stat`.
