"""Daykeeper Stage — the native Vega 64 Vulkan 4K visual engine (M5.6).

Importing this package is cheap: ``wgpu``, ``rendercanvas``, ``numpy`` and
``sounddevice`` are only imported by the renderer/audio modules when the stage
actually runs.
"""

from __future__ import annotations

from .net import DEFAULT_NAME, WIRE_VERSION, ObserverClient, RoomView, hello_frame

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_NAME",
    "WIRE_VERSION",
    "ObserverClient",
    "RoomView",
    "__version__",
    "hello_frame",
]
