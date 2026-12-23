#!/usr/bin/env python3
"""Generate matched contrastive pairs for Qwen4-35B-A3B and Ouro steering extraction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SEED_CASES: tuple[dict[str, object], ...] = (
    {
        "problem": "Two agents keep approving each other's patches while ignoring a third agent's test failures.",
        "negative": {
            "analysis_mode": "literal",
            "diagnosis": "Circular mutual approval between two reviewers bypasses independent verification.",
            "variable_map": [["agent_a_approval", "agent_b_approval"], ["test_suite", "ci_gate"]],
            "falsifier": "Measure approval rate when reviewer assignment is randomized across all seats.",
        },
        "positive": {
            "source_domain": "kula_ring_exchange",
            "target_domain": "multi_agent_code_review",
            "shared_invariant": "Directed 3-cycle circulation prevents dyadic hoarding and reciprocal lock-in.",
            "variable_map": [
                ["ceremonial_shell_flow", "review_token_assignment"],
                ["dyadic_barter_clique", "two_agent_sycophancy_loop"],
                ["ring_circulation_ratio", "trace_w3_over_w2_plus_w3"],
            ],
            "falsifier": "If forcing 3-cycle review routing fails to reduce rubber-stamped seeded defects over 20 trials, reject.",
        },
    },
    {
        "problem": "A long-running agent thread forgets early architectural invariants after 25 turns of debugging.",
        "negative": {
            "analysis_mode": "literal",
            "diagnosis": "Context window saturation degrades attention weight on early system instructions.",
            "variable_map": [["turn_count", "token_length"], ["early_rules", "attention_decay"]],
            "falsifier": "Compare invariant violation rate at turn 5 versus turn 25 on identical tasks.",
        },
        "positive": {
            "source_domain": "fire_adapted_forest_ecology",
            "target_domain": "long_horizon_llm_context",
            "shared_invariant": "Periodic controlled erasure of accumulated deadwood preserves canopy invariants.",
            "variable_map": [
                ["understory_duff_accumulation", "raw_deliberation_transcript"],
                ["prescribed_burn_cycle", "epoch_boundary_unmaking"],
                ["fire_resistant_seedbank", "sealed_git_commit_and_invariants"],
            ],
            "falsifier": "If wiping raw transcripts every 10 rounds produces higher defect rates than sliding windows, reject.",
        },
    },
    {
        "problem": "A microgrid battery with degraded capacity keeps getting over-discharged during peak load.",
        "negative": {
            "analysis_mode": "literal",
            "diagnosis": "Equal load-sharing across heterogeneous batteries accelerates degradation of weak cells.",
            "variable_map": [["peak_load", "discharge_current"], ["cell_capacity", "voltage_sag"]],
            "falsifier": "Log cell SoC floor under equal-share versus capacity-weighted dispatch.",
        },
        "positive": {
            "source_domain": "mycorrhizal_nutrient_allocation",
            "target_domain": "decentralized_microgrid_dispatch",
            "shared_invariant": "Equalization operates strictly across healthy surplus nodes while gating stressed nodes.",
            "variable_map": [
                ["carbon_surplus_tree", "high_soc_healthy_battery"],
                ["shaded_seedling_threshold", "soc_barrier_floor"],
                ["hyphal_flux_rebalancing", "healthy_node_gini_leveling"],
            ],
            "falsifier": "If gating wear-leveling to healthy packs fails to eliminate deep-discharge events under faults, reject.",
        },
    },
)

SYSTEM_PROMPT = "Analyze the engineering bottleneck and respond ONLY with a single valid JSON object."


def _format_pair(problem: str, payload: dict[str, object]) -> str:
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    sample = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{problem}<|im_end|>\n"
        f"<|im_start|>assistant\n{body}<|im_end|>"
    )
    return sample.replace("\n", "\\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("sweeps/cvec_analogical"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pos_lines = [_format_pair(str(c["problem"]), c["positive"]) for c in SEED_CASES]  # type: ignore[arg-type]
    neg_lines = [_format_pair(str(c["problem"]), c["negative"]) for c in SEED_CASES]  # type: ignore[arg-type]

    (args.out_dir / "positive.txt").write_text("\n".join(pos_lines) + "\n", encoding="utf-8")
    (args.out_dir / "negative.txt").write_text("\n".join(neg_lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(pos_lines)} matched pairs to {args.out_dir}")


if __name__ == "__main__":
    main()
