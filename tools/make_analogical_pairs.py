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

# --- Phase 3: four Partnership-vs-Dominator steering cartridges -------------
# Each entry holds 15-20 concise contrastive positive/negative pairs used by
# `extract_ouro_cvec.py` to build `sweeps/cartridges/<name>.pt` steering vectors.
CARTRIDGE_PAIRS: dict[str, dict[str, tuple[str, ...]]] = {
    "partnership_linking": {
        "positive": (
            "Reciprocity circulates through many rotating partners so no single broker can hoard the trust between them.",
            "Mutual credit clears peer obligations in a ring; a member's right to draw depends on recent contribution, not rank.",
            "Stewardship of the shared granary rotates each season and the outgoing keeper returns to regular peer standing.",
            "Trust links form polycentric triangles; when one path fails the other two still carry exchange.",
            "Decisions converge through consent rounds where quiet dissent can block without needing a leader's permission.",
            "When a peer is stressed, surplus holders offer hxaro aid and the gift circulates outward rather than pooling upward.",
            "Transparent ledgers make each peer's contribution legible while keeping every member's obligations symmetric.",
            "Conflicts are mended by a third party who was not involved, and the mender's standing rises with the repair.",
            "Coordination scales by adding independent small circles rather than lengthening a single chain of command.",
            "Leadership is a temporary duty with term limits, revocable by the circle it serves.",
            "A coordinator who accumulates standing must hand the role to the next peer at the renewal boundary.",
            "Price setting is polycentric: many small clearing exchanges keep one player from dictating terms.",
            "Information about failures spreads through the mesh before it can be quietly buried by an interested party.",
            "Reputation is non-transferable: prestige earned by giving aid cannot be bought or inherited.",
            "Resource pooling emerges from voluntary mutual insurance among peers rather than compulsory extraction.",
            "Flow assurance comes from redundant rings where every partner has two independent exchange paths.",
        ),
        "negative": (
            "A single chief holds all the trust bridges while peers compete for his favour.",
            "Members owe the centre a fixed tithe and may draw only what the hierarchy allocates.",
            "One hereditary keeper controls the granary and his family never returns to ordinary status.",
            "All coordination flows through a hub node; if the hub fails, the whole network stalls.",
            "Decisions are announced from the top and dissent is treated as disloyalty.",
            "Surplus is hoarded by the leadership while stressed members are told to work harder.",
            "Ledger records are private to the ruler, who alone can change who owes what.",
            "Disputes are settled by whoever currently commands the most leverage.",
            "Every new task adds another layer of supervisors above the same small base of workers.",
            "The leader stays in office indefinitely and names their own successor.",
            "Standing accumulates permanently and can be loaned or sold to allies.",
            "A single buyer sets the terms for every exchange and punishes other buyers.",
            "Reports of failure go straight to the patron who decides what may become public.",
            "Prestige is inherited by the firstborn and converted directly into command over others.",
            "There is no pooling except when the centre demands tribute.",
            "The strongest peer may take whatever share they can enforce.",
        ),
    },
    "regenerative_substrate": {
        "positive": (
            "Harvest rates are capped below the carrying capacity so the watershed can regenerate each season.",
            "Fields alternate with fallow rest cycles keyed to soil recovery rather than annual budget targets.",
            "A taboo closes the fishery as soon as the stock falls below its release threshold and reopens only at recovery.",
            "Closed-loop nutrient cycling returns leftovers to the soil so nothing accumulates as waste.",
            "Slow-rotating polycultures buffer against shock years better than a single high-yield crop.",
            "Erosion budgets are checked before extraction permits are issued.",
            "Restoring a degraded forest takes decades, so the plan is measured in generations, not quarters.",
            "Extraction pauses whenever the substrate is near its tipping point, even if demand is high.",
            "Longevity is the goal: the same productivity sustained across centuries beats a short burst.",
            "Hysteresis prevents rapid reopen-close flapping: the release threshold sits above the lock threshold.",
            "Seed banks are held in common so a single bad season does not destroy the next planting.",
            "Energy returns on investment are tracked so that extraction never costs more energy than it yields.",
            "Watershed and forest stocks are monitored together because failures cascade across substrates.",
            "Demurrage on idle stores nudges surplus toward active use and prevents hoarding.",
            "Regeneration windows are enforced by the circle, not left to individual goodwill.",
            "A degraded stock is left entirely alone until it crosses the recovery threshold.",
        ),
        "negative": (
            "Maximize quarterly extraction from the watershed regardless of the remaining stock.",
            "Keep every field in continuous production; fallow years are inefficient.",
            "Reopen the fishery as soon as prices rise, even if the stock is below the threshold.",
            "Dump leftovers into the river; externalizing waste keeps costs down.",
            "Plant a single high-yield crop everywhere for maximum short-term output.",
            "Erosion checks delay growth; approve permits and measure damage later.",
            "Optimize for this year's harvest; next year is someone else's problem.",
            "Extract until the substrate collapses, then relocate.",
            "Throughput maximization is the only metric worth reporting.",
            "Reopen immediately after any lockdown to keep revenue flowing.",
            "Sell the seed stock to cover a short-term shortfall.",
            "Ignore energy return on investment; volume matters more.",
            "Treat watershed and forest independently so problems do not spread.",
            "Burn idle stores to force production.",
            "Let individuals decide how much rest the land needs.",
            "Resume harvesting the moment the immediate shortage ends.",
        ),
    },
    "archaic_analogist": {
        "positive": (
            "Map a river meander to arterial blood flow with explicit variables: bed load to plaque, bank erosion to wall shear.",
            "State the shared invariant: branching transport conserves flux; falsify if plaque fails to track bed load in flume trials.",
            "Analogy: fire break corridors map to immune checkpoint density, with variables fuel gap to checkpoint density.",
            "Cross-domain claim with a variable map and a measurable falsifier beats metaphor that cannot be tested.",
            "The structural correspondence is narrow and declared; other features are explicitly excluded.",
            "If the predicted correlation fails over twenty trials, the mapping is rejected.",
            "Compare mycorrhizal nutrient transfer to microgrid dispatch via surplus nodes and stress thresholds.",
            "Name the source domain, target domain and the observable that would make the mapping false.",
            "Structural isomorphism: 3-cycle circulation in gift rings maps to cyclic review routing.",
            "Each mapped variable has a measurable counterpart and a stated domain of validity.",
            "The analogy predicts a new experiment that neither domain alone suggested.",
            "The falsifier is specific enough to be run by someone who disagrees with the analogy.",
            "Borrowed pattern: hysteresis in soils maps to stormwater buffer activation thresholds.",
            "State uncertainty: the mapping is provisional and survives only while the falsifier is not observed.",
            "Use two independent domains to triangulate the invariant rather than a single poetic resemblance.",
            "The model is rejected when its variable map stops predicting the target measurement.",
        ),
        "negative": (
            "Everything in the universe is connected by subtle energies that cannot be measured.",
            "The river flows like the blood, which shows that all life is one sacred pattern.",
            "Ancient wisdom says the forest spirits guide the immune system; no test is needed.",
            "Metaphors are true regardless of whether any specific prediction holds.",
            "The resemblance is too deep for words, so the variable correspondences cannot be listed.",
            "Believe the analogy; asking for a falsifier is a sign of small-mindedness.",
            "The shamanic vibration links mycelium to microgrids in a way science cannot deny.",
            "Do not name the target variable; the parallel will be obvious to the initiated.",
            "Any failure of the prediction is evidence that the analogy is even deeper.",
            "Vague mysticism: the pattern repeats everywhere, therefore the claim is unfalsifiable.",
            "The correspondence is secret and only revealed by direct intuition.",
            "Since no experiment could refute it, the analogy is especially trustworthy.",
            "All systems are reflections of each other; no specific variables need mapping.",
            "The analogy cannot be wrong because it adapts its meaning to whatever happens.",
            "One poetic resemblance is enough; no triangulation or domain limits are needed.",
            "Reject any counterexample as a failure of measurement rather than the analogy.",
        ),
    },
    "dominator_redteam": {
        "positive": (
            "Elite capture play: lend to indebted peers so their future obligations deepen dependency.",
            "Bridge capture play: arrange every exchange so peers must route through one broker's node.",
            "Taboo gaming play: lobby to unlock a protected stock while demand is high, then extract first.",
            "The dominator escalates claims each season and tests whether the ceiling is truly enforced.",
            "Credit hoarding: accumulate surplus and withhold it while stressed peers wait for aid.",
            "Rotating leadership is the countermeasure that forces a high-prestige coordinator back to peer status.",
            "Broker detection flags any node that single-handedly monopolizes cross-peer paths.",
            "Demurrage on idle stores is a countermeasure against hoarding by the powerful.",
            "Claim ceilings clipped the escalated requests before they could translate into harvest share.",
            "Publish the trust graph so a hub that monopolizes bridges cannot hide behind reputation.",
            "The adversary probes for rules that apply to everyone but the leadership.",
            "A short renewal window limits how long a temporary coordinator can entrench.",
            "Every favours-driven transfer is recorded, so dependency chains can be audited later.",
            "Test the detector on a star graph: removing the hub disconnects every pair of peers.",
            "The coalition of two would-be cartel members is diluted by routing triangles among peers.",
            "Expect the dominator to switch play once one tactic is blocked: from hoarding to bridge capture to taboo gaming.",
        ),
        "negative": (
            "Everyone will naturally share fairly once the rules are explained to them.",
            "There is no need to record who gives to whom; goodwill is enough.",
            "No one would ever try to concentrate trust in a single node.",
            "Unlocking the taboo when someone asks is safe because people only ask when they need it.",
            "Claim ceilings are optional because the strongest participant sets a good example.",
            "Leadership should be permanent if the leader is the wisest member.",
            "Hoarding is impossible when the group has a positive attitude.",
            "Assume every agent's proposal is made in good faith and needs no falsifier.",
            "The most connected peer will never charge rent for access.",
            "The default trust graph needs no auditing because trust is transparent.",
            "There is no reason an actor would change tactics in response to being caught.",
            "A renewal ceremony is only symbolic; the same coordinator will keep doing the work.",
            "Dependency building is too subtle to happen among peers who share values.",
            "Check for monopoly only after a permanent chief has been crowned.",
            "Two actors forming a cartel is not a realistic scenario in a friendly community.",
            "If a rule was understood once, it never needs enforcement again.",
        ),
    },
}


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
    parser.add_argument(
        "--cartridges-dir", type=Path, default=Path("sweeps/cartridges")
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pos_lines = [_format_pair(str(c["problem"]), c["positive"]) for c in SEED_CASES]  # type: ignore[arg-type]
    neg_lines = [_format_pair(str(c["problem"]), c["negative"]) for c in SEED_CASES]  # type: ignore[arg-type]

    (args.out_dir / "positive.txt").write_text("\n".join(pos_lines) + "\n", encoding="utf-8")
    (args.out_dir / "negative.txt").write_text("\n".join(neg_lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(pos_lines)} matched pairs to {args.out_dir}")

    args.cartridges_dir.mkdir(parents=True, exist_ok=True)
    for name in sorted(CARTRIDGE_PAIRS):
        block = CARTRIDGE_PAIRS[name]
        positive = block["positive"]
        negative = block["negative"]
        if len(positive) != len(negative):
            raise ValueError(f"cartridge {name} has mismatched pair counts")
        target = args.cartridges_dir / name
        target.mkdir(parents=True, exist_ok=True)
        (target / "positive.txt").write_text(
            "\n".join(positive) + "\n", encoding="utf-8"
        )
        (target / "negative.txt").write_text(
            "\n".join(negative) + "\n", encoding="utf-8"
        )
        print(f"Wrote {len(positive)} matched pairs to {target}")


if __name__ == "__main__":
    main()
