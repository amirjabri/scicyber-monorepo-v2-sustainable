"""Vendored V1 Tier-1/Tier-2 simulation kernel (daykeeper parity).

Two packages are vendored verbatim from the V1 monorepo so the live session
math and the WebGPU UBO payloads stay byte-identical:

* ``_engine.scicyber`` -- V1 Tier-1 controller/harness/spectral stack
* ``_engine.tribe``    -- V1 Tier-2 world runner, lattice, meme ecology, trust,
                         oral archive, glyph grammar, ritual engine and scenarios

Only the domain-neutral ceremony contracts (``RitualPhase``, seat roles,
``SeatSignal``, ``HecdeTelemetry``, ``PerceptualFrame``, the ceremony arc FSM and
``participation_ratio``) come from the shared Tier 2 ``shamanic_engine``.
"""

from __future__ import annotations

__all__: list[str] = []
