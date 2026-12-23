"""Singing Circle (Tier 3): the V1 Daykeeper World + native stage, ported.

Layout
------
* ``singing_circle.world``     -- hub server, rooms, session, analyzer, wire (``WIRE_VERSION = 1``)
* ``singing_circle.stage``     -- native Vulkan stage (optional ``[stage]`` extra), 2,880-byte UBO
* ``singing_circle.daykeeper`` -- Daykeeper Tier-0 protocol: intents, clay tablets, 16x16 loom
* ``singing_circle._engine``   -- vendored V1 Tier-1/Tier-2 simulation (world, trust, controller)

Only the domain-neutral ceremony contracts are imported from Tier 2
(``shamanic_engine``); the rest of the V1 engine is vendored under ``_engine``
for byte parity (``WIRE_VERSION == 1``, ``STAGE_UNIFORM_BYTES == 112``,
``UBO_TOTAL_BYTES == 2880``).
"""

from __future__ import annotations

__version__ = "2.2.0"
