# 2,880-Byte Visual-Language UBO & Procedural Grammar Specification

## 1. Two-Channel Semiotic Split
- **Channel A (Discrete Compositional Syntax):** Fixed, learnable geometric primitives in 16 Glyph slots (5-stroke procedural SDF + fusion determinatives) and 32 typed directed Bridge slots.
- **Channel B (Continuous Somatic & Lineage Field):** `kene_sim.wgsl`, Chokwe-inspired Eulerian mirror-curve unity (`component_count == 1` vs. split), `StateJEPA` manifold drift, and 8 Myth lineage rings (`ClayTablet` memory).

**Cultural Sovereignty Boundary:** All graphics are original procedural math extracting structural operators (spatialized rings, 5-stroke minimalist seals, monolinear mirror curves, base-plus-modifier fusion). Zero authentic Indigenous ceremonial emblems are copied.

---

## 2. Exact 2,880-Byte Layout (`<720f`, 16-Byte `vec4<f32>` Aligned)

| Section | Byte Offset | Slot Size | Count | Total Bytes | `vec4<f32>` / Slot |
|---|---:|---:|---:|---:|---:|
| **Globals** | `0` | `64 B` | `1` | `64 B` | `4` |
| **Glyphs** | `64` | `48 B` | `16` | `768 B` | `3` |
| **Bridges** | `832` | `48 B` | `32` | `1,536 B` | `3` |
| **Myths** | `2,368` | `64 B` | `8` | `512 B` | `4` |
| **Total** | — | — | — | **`2,880 B`** | **`720 f32`** |

---

## 3. Determinism & Epistemic Honesty Equations

### Hash-Seed-Invariant Scalar (`unit_hash`)
```text
u(tag, key) = int(canonical_sha256({"tag": tag, "key": key})[0:8], 16) / 0xFFFFFFFF  in [0, 1]
```

### Epistemic Solidity (`epistemic_solidity`)
Let `rho = loop_contraction_log_ratio` (if `NaN` or `inf`, coerce `rho = +1.0`):
```text
s_loop(rho) = clamp((0.25 - rho) / 0.85, 0.0, 1.0)

if honest_passed:
    solidity = s_loop(rho)
else:
    solidity = min(0.25, 0.5 * s_loop(rho))

jitter_amp = clamp(1.0 - solidity + (0.35 if not honest_passed else 0.0), 0.0, 1.0)
```
- **Contracting + PASS (`rho <= -0.60`):** `solidity = 1.00, jitter_amp = 0.00` (crisp, luminous, locked).
- **Marginal + PASS (`rho = 0.00`):** `solidity = 0.29, jitter_amp = 0.71` (visible shimmer).
- **Any FAIL:** `solidity <= 0.25, jitter_amp = 1.00` (translucent, dashed fractured wireframe).

---

## 4. Slot Field Map

### Section 0: Globals (`64 B`, offsets `0..63`)
- `g0`: `(active_glyphs, active_bridges, active_myths, honest_pass_ratio)`
- `g1`: `(mean_solidity, mean_contraction_norm, mean_depth_norm, global_jitter)`
- `g2`: `(steering_alpha_l1, steering_alpha_l2, kuramoto_order_r, kula_circulation_ratio)`
- `g3`: `(ritual_phase_id, governance_regime_id, taboo_hush_active, epoch_progress)`

### Section 1: Glyphs (`16 x 48 B`, offsets `64..831`)
- Placement:
  - `domain_kind = 1` (Source): west arc `theta in [5*pi/8, 11*pi/8]`, `r = 0.56`
  - `domain_kind = 2` (Target): east arc `theta in [-3*pi/8, 3*pi/8]`, `r = 0.56`
  - `domain_kind = 3` (Falsifier / Invariant): inner north/south witness band, `r = 0.28`
- Cap eviction (> 16): sort by `(is_anchor DESC, honest_incident_count DESC, degree DESC, canonical_name ASC)`.
- Words:
  - `v0`: `(pos_x, pos_y, radius, domain_kind)`
  - `v1`: `(solidity, epistemic_heat, seat_phase_rad, glyph_seed)`
  - `v2`: `(honest_passed, depth_norm, lineage_persistence, flags)` — flags bitmask: `1=anchor, 2=contested, 4=falsified`.

### Section 2: Bridges (`32 x 48 B`, offsets `832..2367`)
- Typed `bridge_kind`: `1=ISOMORPHISM`, `2=FALSIFIER_BOUND`, `3=RUPTURE_REJECT`, `4=KULA_REPAIR`.
- Cap eviction (> 32): sort by `(bridge_kind == 3 DESC, honest_passed DESC, weight DESC, src_slot ASC, dst_slot ASC, bridge_kind ASC)`.
- Words:
  - `v0`: `(src_slot, dst_slot, weight, bridge_kind)`
  - `v1`: `(solidity, contraction_norm, steering_alpha, arc_curvature)`
  - `v2`: `(kula_cycle_member, verdict_code, jitter_amp, flags)` — flags: `1=kintsugi_gold, 2=steered_l12, 4=clamped`; `verdict_code`: `0=none, 1=pass, 2=bad_map, 3=unfalsifiable, 4=sandbox_fail, 5=divergent`.

### Section 3: Myths (`8 x 64 B`, offsets `2368..2879`)
- Slot `0`: Active reasoning envelope (carries mirror-curve coherence + optional `StateJEPA` `manifold_x/y` center offset).
- Slots `1..7`: 7 most recent surviving `ClayTablet` epochs (oldest evicted first).
- Words:
  - `v0`: `(center_x, center_y, outer_radius, inner_radius)`
  - `v1`: `(regime_code, phase_code, survival_score, erosion_level)`
  - `v2`: `(kula_ratio, mean_contraction, taboo_locked, epoch_age_norm)`
  - `v3`: `(glyph_mask_lo, glyph_mask_hi, seal_seed_a, seal_seed_b)` — 16-bit membership split into two exact 8-bit integers (`0..255`) for lossless `f32` storage.

### Compatibility Rule with Existing V1 `glyph_lexicon.wgsl`
Do NOT alter existing WGSL byte layout or break `pack_lexicon_ubo(cue)`. Always audit existing struct fields first and bind `LexiconProjection` channels onto existing luminance, fracture, seed, type, and phase floats (repurposing unused pad floats only if available and zero-filled in V1).
