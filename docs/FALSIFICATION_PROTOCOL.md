# Empirical Falsification Protocol

Every theoretical claim in this repository must survive explicit null-hypothesis testing with failed runs preserved in `sweeps/` and `sweeps/sim_archive/ledger.jsonl`.

## Experiment 1 — Per-Loop Steering Null Test (Phase 3, Vega 64)
- **Hypothesis:** Injecting cognitive-operator steering cartridges on `Ouro-1.4B-Thinking` Loops 1-2 (locking Loops 3-4 to `0.0`) improves valid, novel `GL-HONEST-06` analogical discoveries over unsteered and prompt-only baselines without collapsing JSON parse rates.
- **Arms:** (A) Unsteered `Ouro-1.4B-Thinking`, (B) Prompt-only persona framing, (C) Per-loop steered cartridges (`partnership_linking`, `regenerative_substrate`, `archaic_analogist`, `dominator_redteam`).
- **Metrics (logged to `sweeps/ouro_ablation_v1.jsonl`):** JSON parse failure rate, `GL-HONEST-06` pass rate, unique variable-map structural diversity, `loop_contraction_log_ratio`, and tokens/sec.
- **Falsification Criterion:** Steered arm fails to exceed both unsteered and prompt-only baselines on held-out prompts or raises parse failures > 15% above baseline.

## Experiment 2 — Adaptive Dominator Red-Team Stress Test (Phase 2)
- **Hypothesis:** Neolithic partnership leveling mechanisms (`DT-CBF` + hysteresis fallow + `Tr(W^3)` *Kula* + seasonal leadership rotation + centrality detection + *Sacred Unmaking*) prevent elite capture across 1,000 epochs.
- **Adversary:** Adaptive Elite-Capture agent attempting credit hoarding, trust-bridge monopolization, and taboo-unlock gaming.
- **Falsification Criterion:** Adversary achieves sustained broker centrality > 0.65, collapses substrate below `0.22 K`, or captures > 50% of active ledger flow for >= 50 consecutive epochs.

## Experiment 3 — Blind Human Visual-Grammar Legibility Test (Phase 1)
- **Hypothesis:** Naive observers with zero English text and <= 3 minutes of wordless exposure can distinguish four core states encoded by the 2,880-byte `LexiconProjection` grammar: (1) verified analogy + monolinear unity, (2) unverified/divergent fracture, (3) clique/rupture mirror-curve split, (4) third-party *Kintsugi* gold repair.
- **Protocol:** Present 12 randomized silent 15-second clips from `singing-stage` (`glass_box` demo variants) with all text labels hidden; record observer classification accuracy and response latency.
- **Falsification Criterion:** Accuracy <= 60% (chance = 25%) or observers systematically confuse rejected wireframes with solid verified analogies.

## Experiment 4 — `StateJEPA` Ecological Asymmetry & Early Warning (Phase 4)
- **Hypothesis:** A lightweight `SIGReg` + IQE/MRN `StateJEPA` trained on reward-free cassette trajectories (a) learns directional crash-vs-recovery asymmetry (`d(crash -> healthy) > 1.5 * d(healthy -> crash)`), (b) triggers `ConcernAccumulator` via latent surprise earlier than static `0.38 K` fallow thresholds on held-out droughts/cartels, and (c) reduces wasted `Ouro` / `SandboxGatePort` retries via `pre_screen_candidates()`.
- **Falsification Criterion:** Learned distances remain symmetric (`ratio < 1.15`), latent embeddings collapse (`latent_std_mean < 0.3`), or pre-screening fails to beat random candidate ordering.
