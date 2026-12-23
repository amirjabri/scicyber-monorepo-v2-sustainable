"""scicyber (Tier 1) — spectral kernels and the numbers that judge a topology.

Standard library only, apart from the optional ``[torch]`` extra used by the
steering modules. Tier 1 may import ``glyphlang`` and nothing above it.

Public surface:

* :mod:`scicyber.linalg` — Laplacians, a pure-Python Jacobi eigensolver, the
  Fiedler value, and von Neumann entropy.
* :mod:`scicyber.topology` — domain-neutral topology state and participation
  ratio.
* :mod:`scicyber.steering` — regime-aware gain and the backend seam.
* :mod:`scicyber.harness` — rules, truth gating, bounded retry and traces.
"""

from __future__ import annotations

from .dt_cbf import BarrierConstraint, project_dt_cbf
from .harness import (
    GlyphRuleSet,
    Harness,
    HarnessOutcome,
    RejectionCode,
    RetryConfig,
    StepTrace,
    ToneBounds,
    TruthContext,
    TruthValidator,
    TruthVerdict,
    ValidationResult,
    write_step_trace,
)
from .hecde_integrator import (
    DEFAULT_XI,
    TWO_PI,
    HecdeParams,
    HecdeState,
    benettin_tangent_rk4,
    coupling_entropy,
    geodesic_sphere_step,
    rk4_euclidean_step,
    thomas_jacobian,
    thomas_rhs,
)
from .linalg import (
    build_adjacency,
    degree,
    fiedler,
    jacobi_eigen,
    jacobi_eigenvalues,
    laplacian,
    normalized_laplacian,
    von_neumann_entropy,
)
from .oscillators import (
    frustrated_phase_derivative,
    phase_complementarity,
    prosodic_echo_similarity,
    spectral_interleaving,
)
from .steering import (
    ControllerConfig,
    HyperspaceAlphaController,
    MockSteerableBackend,
    SteerableModelBackend,
    SteeringDecision,
    apply_steering,
)
from .topology import Regime, TopologyState, participation_ratio

__version__ = "0.3.0"

__all__ = [
    "DEFAULT_XI",
    "TWO_PI",
    "BarrierConstraint",
    "ControllerConfig",
    "GlyphRuleSet",
    "Harness",
    "HarnessOutcome",
    "HecdeParams",
    "HecdeState",
    "HyperspaceAlphaController",
    "MockSteerableBackend",
    "Regime",
    "RejectionCode",
    "RetryConfig",
    "SteerableModelBackend",
    "SteeringDecision",
    "StepTrace",
    "ToneBounds",
    "TopologyState",
    "TruthContext",
    "TruthValidator",
    "TruthVerdict",
    "ValidationResult",
    "__version__",
    "apply_steering",
    "benettin_tangent_rk4",
    "build_adjacency",
    "coupling_entropy",
    "degree",
    "fiedler",
    "frustrated_phase_derivative",
    "geodesic_sphere_step",
    "jacobi_eigen",
    "jacobi_eigenvalues",
    "laplacian",
    "normalized_laplacian",
    "participation_ratio",
    "phase_complementarity",
    "project_dt_cbf",
    "prosodic_echo_similarity",
    "rk4_euclidean_step",
    "spectral_interleaving",
    "thomas_jacobian",
    "thomas_rhs",
    "von_neumann_entropy",
    "write_step_trace",
]
