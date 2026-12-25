"""4 families / 13 hidden mechanisms of the confederacy simulation (pure stdlib)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Mechanism:
    key: str
    family: str
    label: str
    description: str
    primary_gauge: str


@dataclass(frozen=True, slots=True)
class MechanismFamily:
    key: str
    label: str
    mechanisms: tuple[str, ...]


MECHANISMS: tuple[Mechanism, ...] = (
    Mechanism(
        "fallow_rotation",
        "ecological",
        "Fallow rotation",
        "Periodically withdraw commons from extraction so stocks recover.",
        "warming",
    ),
    Mechanism(
        "drought_risk_pooling",
        "ecological",
        "Drought risk pooling",
        "Pool regional reserves across a shock basin before extracting.",
        "conflict",
    ),
    Mechanism(
        "kula_redistribution",
        "ecological",
        "Kula redistribution",
        "Circular gift exchange moves surplus towards the reserve-poor.",
        "debt_stress",
    ),
    Mechanism(
        "regenerative_commons",
        "ecological",
        "Regenerative commons",
        "Reinvest a share of extraction into regeneration of the substrate.",
        "toxicity",
    ),
    Mechanism(
        "rotating_stewardship",
        "governance",
        "Rotating stewardship",
        "Rotate the stewardship seat so no actor monopolises the bridge.",
        "corruption",
    ),
    Mechanism(
        "prestige_rotation",
        "governance",
        "Prestige rotation",
        "Decay prestige claims at each renewal boundary.",
        "corruption",
    ),
    Mechanism(
        "taboo_ceiling",
        "governance",
        "Taboo ceiling",
        "Hard extraction taboo triggers when a commons falls below its floor.",
        "warming",
    ),
    Mechanism(
        "claim_ceiling",
        "anti_dominator",
        "Claim ceiling",
        "Institutional per-peer claim ceiling caps extraction demand.",
        "debt_stress",
    ),
    Mechanism(
        "counter_power_audit",
        "anti_dominator",
        "Counter-power audit",
        "Flag hoarding actors whose reserve share exceeds the threshold.",
        "corruption",
    ),
    Mechanism(
        "bridge_diversity_audit",
        "anti_dominator",
        "Bridge diversity audit",
        "Bound the centrality share any single flow broker may hold.",
        "conflict",
    ),
    Mechanism(
        "falsifier_requirement",
        "epistemic",
        "Falsifier requirement",
        "Every proposal must carry a testable falsifier before it is admitted.",
        "toxicity",
    ),
    Mechanism(
        "variable_map_diversity",
        "epistemic",
        "Variable-map diversity",
        "Analogy audits require at least two distinct structural mappings.",
        "conflict",
    ),
    Mechanism(
        "kintsugi_repair",
        "epistemic",
        "Kintsugi repair",
        "Ruptured relations are repaired publicly rather than hidden.",
        "toxicity",
    ),
)

MECHANISM_BY_KEY: dict[str, Mechanism] = {m.key: m for m in MECHANISMS}

FAMILIES: tuple[MechanismFamily, ...] = (
    MechanismFamily(
        "ecological",
        "Ecological substrate",
        (
            "fallow_rotation",
            "drought_risk_pooling",
            "kula_redistribution",
            "regenerative_commons",
        ),
    ),
    MechanismFamily(
        "governance",
        "Governance rotation",
        ("rotating_stewardship", "prestige_rotation", "taboo_ceiling"),
    ),
    MechanismFamily(
        "anti_dominator",
        "Anti-dominator guards",
        ("claim_ceiling", "counter_power_audit", "bridge_diversity_audit"),
    ),
    MechanismFamily(
        "epistemic",
        "Epistemic hygiene",
        (
            "falsifier_requirement",
            "variable_map_diversity",
            "kintsugi_repair",
        ),
    ),
)

#: Linear effect coefficients applied each epoch when the mechanism is active.
MECHANISM_EFFECTS: dict[str, dict[str, float]] = {
    "fallow_rotation": {"regen": 0.06, "warming": -0.05},
    "drought_risk_pooling": {"conflict": -0.06, "shock": -0.04},
    "kula_redistribution": {"debt_stress": -0.07, "hoarding": -0.03},
    "regenerative_commons": {"regen": 0.05, "toxicity": -0.05},
    "rotating_stewardship": {"corruption": -0.06, "centrality": -0.04},
    "prestige_rotation": {"corruption": -0.04},
    "taboo_ceiling": {"warming": -0.06, "extraction": -0.08},
    "claim_ceiling": {"debt_stress": -0.05, "extraction": -0.05},
    "counter_power_audit": {"corruption": -0.05, "hoarding": -0.04},
    "bridge_diversity_audit": {"conflict": -0.04, "centrality": -0.05},
    "falsifier_requirement": {"toxicity": -0.04},
    "variable_map_diversity": {"conflict": -0.03},
    "kintsugi_repair": {"toxicity": -0.06, "conflict": -0.02},
}


def mechanism_keys() -> tuple[str, ...]:
    return tuple(m.key for m in MECHANISMS)


def family_keys() -> tuple[str, ...]:
    return tuple(f.key for f in FAMILIES)


def resolve_mechanisms(
    *, enabled: tuple[str, ...] | None = None, disabled: tuple[str, ...] = ()
) -> tuple[str, ...]:
    """Resolve the active mechanism set (all by default, minus ``disabled``)."""
    base = tuple(mechanism_keys()) if enabled is None else tuple(enabled)
    unknown = [key for key in tuple(base) + tuple(disabled) if key not in MECHANISM_BY_KEY]
    if unknown:
        raise ValueError(f"unknown mechanism keys: {sorted(set(unknown))}")
    disabled_set = set(disabled)
    return tuple(key for key in base if key not in disabled_set)


__all__ = [
    "FAMILIES",
    "MECHANISMS",
    "MECHANISM_BY_KEY",
    "MECHANISM_EFFECTS",
    "Mechanism",
    "MechanismFamily",
    "family_keys",
    "mechanism_keys",
    "resolve_mechanisms",
]
