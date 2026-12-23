"""Tier 2 seasonal governance topology switcher (Abundance / Scarcity / Renewal)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from shamanic_engine.ledger import MICRO_UNIT


class GovernanceRegime(str, Enum):
    """Seasonal topology states adapted from egalitarian society regime switching."""

    ABUNDANCE_EXPLORE = "abundance_explore"
    SCARCITY_POOLING = "scarcity_pooling"
    UNMAKING_RENEWAL = "unmaking_renewal"


@dataclass(frozen=True, slots=True)
class RegimeParameters:
    """Control parameters active under the selected seasonal regime."""

    regime: GovernanceRegime
    contrarian_gain: float
    coherer_gain: float
    max_transfer_micro: int
    demurrage_bps: int
    hxaro_aid_required: bool
    allow_extraction: bool
    extraction_throttle: float


def select_governance_regime(
    *,
    min_substrate_ratio: float,
    any_taboo_active: bool,
    kula_flagged: bool,
    ftle: float,
    epoch_turn: int,
    epoch_max_turns: int = 12,
) -> RegimeParameters:
    """Deterministically switch governance topology from slow-variable substrate + social state."""
    if epoch_turn >= epoch_max_turns:
        return RegimeParameters(
            regime=GovernanceRegime.UNMAKING_RENEWAL,
            contrarian_gain=0.40,
            coherer_gain=1.25,
            max_transfer_micro=25 * MICRO_UNIT,
            demurrage_bps=400,
            hxaro_aid_required=True,
            allow_extraction=False,
            extraction_throttle=0.0,
        )

    if any_taboo_active or min_substrate_ratio < 0.52:
        return RegimeParameters(
            regime=GovernanceRegime.SCARCITY_POOLING,
            contrarian_gain=0.65,
            coherer_gain=1.35,
            max_transfer_micro=40 * MICRO_UNIT,
            demurrage_bps=500,
            hxaro_aid_required=True,
            allow_extraction=not any_taboo_active,
            extraction_throttle=0.45 if not any_taboo_active else 0.0,
        )

    contrarian = 1.25 if (kula_flagged or ftle < 0.45) else 1.05
    return RegimeParameters(
        regime=GovernanceRegime.ABUNDANCE_EXPLORE,
        contrarian_gain=contrarian,
        coherer_gain=0.95,
        max_transfer_micro=100 * MICRO_UNIT,
        demurrage_bps=200,
        hxaro_aid_required=False,
        allow_extraction=True,
        extraction_throttle=1.0,
    )
