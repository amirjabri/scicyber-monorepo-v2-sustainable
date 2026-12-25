"""Tier 3 dialectic-lab: local LLM adapters, JSONL cassettes, and Seat 0 sandbox."""

from dialectic_lab.cassette import JsonlCassettePort
from dialectic_lab.dual_rate import (
    DualRateResult,
    DualRateWorker,
    RejectionCounterexample,
    RetryContext,
    RollingTelemetryQueue,
    fast_dt_cbf_check,
    fast_gl_honest_06_check,
)
from dialectic_lab.jepa_advisory import AdvisoryStateJEPAScreen, CandidateScreen
from dialectic_lab.lexicon_cassette import LexiconProjectionCassette
from dialectic_lab.ouro_ablation import (
    ABLATION_ARMS,
    AblationRecord,
    build_schedule,
    run_ablation,
    summarize_ablation,
)
from dialectic_lab.ouro_loop_port import (
    OuroPyTorchLoopPort,
    OuroTurnOutput,
    split_think_and_answer,
)
from dialectic_lab.pixel_gemma_port import OpenAICompatProposalPort, strip_gemma_thoughts
from dialectic_lab.sandbox import (
    DialecticDomainState,
    DialecticReducer,
    SandboxGatePort,
    evaluate_drought_risk_pooling,
)
from dialectic_lab.shadow_mode import ShadowModeWorker, ShadowProposal

__all__ = [
    "ABLATION_ARMS",
    "AblationRecord",
    "AdvisoryStateJEPAScreen",
    "CandidateScreen",
    "DialecticDomainState",
    "DialecticReducer",
    "DualRateResult",
    "DualRateWorker",
    "JsonlCassettePort",
    "LexiconProjectionCassette",
    "OuroPyTorchLoopPort",
    "OuroTurnOutput",
    "OpenAICompatProposalPort",
    "RejectionCounterexample",
    "RetryContext",
    "RollingTelemetryQueue",
    "SandboxGatePort",
    "ShadowModeWorker",
    "ShadowProposal",
    "build_schedule",
    "evaluate_drought_risk_pooling",
    "fast_dt_cbf_check",
    "fast_gl_honest_06_check",
    "run_ablation",
    "split_think_and_answer",
    "strip_gemma_thoughts",
    "summarize_ablation",
]
