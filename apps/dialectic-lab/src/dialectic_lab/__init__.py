"""Tier 3 dialectic-lab: local LLM adapters, JSONL cassettes, and Seat 0 sandbox."""

from dialectic_lab.cassette import JsonlCassettePort
from dialectic_lab.pixel_gemma_port import OpenAICompatProposalPort, strip_gemma_thoughts
from dialectic_lab.sandbox import (
    DialecticDomainState,
    DialecticReducer,
    SandboxGatePort,
    evaluate_drought_risk_pooling,
)

__all__ = [
    "DialecticDomainState",
    "DialecticReducer",
    "JsonlCassettePort",
    "OpenAICompatProposalPort",
    "SandboxGatePort",
    "evaluate_drought_risk_pooling",
    "strip_gemma_thoughts",
]
