"""Live PipeWire monitor FFT tuned 1:1 to the M5.5b *icaro* four bands.

The stream is optional: without ``sounddevice``/``numpy`` (or a monitor device)
``levels`` falls back to a deterministic beat-clock envelope, so the renderer
never stalls and headless tests are reproducible.
"""

from __future__ import annotations

import math
import subprocess
import threading
from typing import Any

BANDS: tuple[tuple[float, float], ...] = (
    (35.0, 90.0),      # fft_sub: heartbeat 82->38 Hz + theta bass
    (90.0, 400.0),     # fft_low: valley drones 55/110/137.5/165 Hz
    (400.0, 2400.0),   # fft_vocal: playVocal F1/F2 formants
    (2400.0, 8000.0),  # fft_shacapa: playShacapa leaf-rattle sweeps
)
TAU = math.pi * 2.0


def fallback_levels(beat_phase: float) -> tuple[float, float, float, float]:
    """A deterministic beat-clock envelope used when no monitor is available."""
    phase = float(beat_phase)
    if not math.isfinite(phase):
        phase = 0.0
    b = (phase % 16.0) / 16.0
    sub = 0.5 + 0.5 * math.sin(TAU * 2.0 * b)
    low = 0.5 + 0.5 * math.sin(TAU * b)
    vocal = 0.5 + 0.5 * math.sin(TAU * 3.0 * b + 1.0)
    shac = 1.0 if int(phase) % 4 == 0 else 0.15
    return (
        max(0.0, min(1.0, sub)),
        max(0.0, min(1.0, low)),
        max(0.0, min(1.0, vocal)),
        max(0.0, min(1.0, shac)),
    )


class AudioFFT:
    """A non-blocking monitor capture with EMA-smoothed band powers."""

    def __init__(
        self,
        device: str | int = "auto",
        *,
        sample_rate: int = 48_000,
        block: int = 1_024,
        enabled: bool = True,
    ) -> None:
        self.device = device
        self.sample_rate = sample_rate
        self.block = block
        self.enabled = enabled
        self._lock = threading.Lock()
        self._levels: tuple[float, float, float, float] | None = None
        self._stream: Any = None
        self._live = False

    # -- discovery ------------------------------------------------------
    def resolve_device(self, sounddevice: Any | None = None) -> str | int | None:
        """Resolve ``auto`` to the PipeWire/Pulse default monitor device."""
        explicit = self.device
        if explicit not in ("auto", "", None):
            if isinstance(explicit, int):
                return explicit
            return str(explicit)
        if explicit in (None, ""):
            return None
        try:
            pivot = subprocess.run(
                ["pactl", "get-default-sink"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if pivot.returncode == 0:
                sink = pivot.stdout.strip()
                if sink:
                    candidate = f"{sink}.monitor"
                    sources = subprocess.run(
                        ["pactl", "list", "short", "sources"],
                        capture_output=True,
                        text=True,
                        timeout=2.0,
                        check=False,
                    )
                    if candidate in sources.stdout:
                        return candidate
        except (OSError, subprocess.SubprocessError):
            pass
        if sounddevice is None:
            return None
        try:
            devices = sounddevice.query_devices()
        except Exception:  # noqa: BLE001
            return None
        for index, info in enumerate(devices):
            name = str(info.get("name", ""))
            if info.get("max_input_channels", 0) and "monitor" in name.lower():
                return index
        return None

    # -- lifecycle ------------------------------------------------------
    def start(self) -> bool:
        if not self.enabled or self.device in (None, "none", ""):
            return False
        try:
            import numpy  # noqa: F401
            import sounddevice
        except Exception:  # noqa: BLE001
            return False
        try:
            resolved = self.resolve_device(sounddevice)
            if resolved is None:
                return False
            stream = sounddevice.InputStream(
                device=resolved,
                channels=1,
                samplerate=self.sample_rate,
                blocksize=self.block,
                callback=self._callback,
            )
            stream.start()
        except Exception:  # noqa: BLE001
            return False
        self._stream = stream
        self._live = True
        return True

    def close(self) -> None:
        stream = self._stream
        self._stream = None
        self._live = False
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:  # noqa: BLE001,S110
                pass

    # -- analysis -------------------------------------------------------
    def _callback(self, indata: Any, _frames: int, _time: Any, _status: Any) -> None:
        try:
            import numpy as np

            data = np.asarray(indata[:, 0], dtype=float)
            window = np.hanning(data.size)
            power = np.abs(np.fft.rfft(data * window)) ** 2
            freqs = np.fft.rfftfreq(data.size, 1.0 / self.sample_rate)
            previous = self._levels or (0.0, 0.0, 0.0, 0.0)
            values: list[float] = []
            for index, (low, high) in enumerate(BANDS):
                selector = (freqs >= low) & (freqs < high)
                mean = float(power[selector].mean()) if bool(selector.any()) else 0.0
                root = math.sqrt(max(0.0, mean))
                value = root / (1.0 + root)
                values.append(
                    max(0.0, min(1.0, 0.75 * previous[index] + 0.25 * value))
                )
            with self._lock:
                self._levels = (values[0], values[1], values[2], values[3])
        except Exception:  # noqa: BLE001  # pragma: no cover - audio glitch
            return

    def levels(
        self, beat_phase: float = 0.0, time_s: float = 0.0
    ) -> tuple[float, float, float, float]:
        """The latest smoothed bands, or the deterministic fallback."""
        if self._live:
            with self._lock:
                if self._levels is not None:
                    return self._levels
        return fallback_levels(beat_phase)

__all__ = ["BANDS", "AudioFFT", "fallback_levels"]
