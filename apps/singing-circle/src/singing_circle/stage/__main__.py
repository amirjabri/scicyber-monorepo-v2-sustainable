"""CLI entry point, offline ``--demo`` source and lazy renderer launch."""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Sequence
from typing import Any

from .net import DEFAULT_NAME, ObserverClient, RoomView

DEFAULT_URL = "ws://127.0.0.1:8000/ws/room/night"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="daykeeper-stage",
        description="Native Vega 64 Vulkan 4K Daykeeper TV stage (M5.6)",
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="observer websocket URL")
    parser.add_argument("--fullscreen", action="store_true", help="borderless 4K TV")
    parser.add_argument("--spores", type=int, default=262_144, help="advected particles")
    parser.add_argument(
        "--render-scale", type=float, default=0.67, help="internal HDR raymarch scale"
    )
    parser.add_argument(
        "--audio-device", default="auto", help="PipeWire monitor device or 'auto'"
    )
    parser.add_argument("--demo", action="store_true", help="offline synthetic state")
    return parser


def _demo_grid() -> tuple[tuple[int, ...], ...]:
    return tuple(tuple((row * 7 + col * 3) % 5 for col in range(16)) for row in range(16))


def demo_view(t: float) -> RoomView:
    """A pure function of elapsed seconds, cycling Optimal -> Wayeb'."""
    clock = max(0.0, float(t))
    wayeb = int(clock // 4.0) % 2 == 1
    bloom = min(1.0, 0.45 + 0.35 * math.sin(clock * 0.4))
    score: tuple[tuple[int, int, int], ...] = ((0, 0, 0), (1, 4, 2), (2, 8, 4))
    if int(clock) % 8 < 4:
        score = score + ((6, 2, 1), (6, 10, 3))
    return RoomView(
        connected=True,
        room_id="demo",
        day=360 + int(clock // 32),
        beat=int(clock * 2) % 16,
        window=22 + int(clock // 8),
        wayeb=wayeb,
        regime="turbulence" if wayeb else "optimal",
        alpha=0.9 + 0.08 * math.sin(clock),
        d_eff=3.4 + 1.2 * math.sin(clock * 0.7),
        bloom=bloom,
        harmony=0.5 if wayeb else 0.2,
        clash=0.35 if wayeb else 0.15,
        covenants=2 if wayeb else 1,
        velocity=0.03 * math.sin(clock * 0.9),
        fracture=wayeb and int(clock) % 16 > 12,
        phase_coherence=0.62 + 0.2 * math.sin(clock * 0.3),
        biomes=(
            ("river_clay", 0.7, 0.6),
            ("brine_flats", 0.55, 0.3),
            ("oak_ridge", 0.66, 0.4),
        ),
        seats=tuple(
            (seat, seat < 2, (seat * 2) % 5) for seat in range(7)
        ),
        score=score,
        edges=((0, 1, 0.7), (1, 2, 0.55), (2, 3, 0.6)),
        weakest_cut=(2, 3, 0.55),
        ancestor=_demo_grid(),
        tablet_hash="demo-tablet",
        covenant_at=max(0.0, clock - 0.4) if wayeb else 0.0,
        trickster_at=max(0.0, clock - 0.2) if int(clock) % 8 < 4 else 0.0,
    )


class DemoSource:
    """A clock-driven ``snapshot()`` source for ``--demo``."""

    demo = True

    def __init__(self) -> None:
        self.started = time.monotonic()

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def snapshot(self) -> RoomView:
        return demo_view(self.elapsed())

    def close(self) -> None:
        return None


class LiveSource:
    """An observer-backed source with the stage's own name."""

    demo = False

    def __init__(self, url: str) -> None:
        self.client = ObserverClient(url, DEFAULT_NAME)

    def elapsed(self) -> float:
        return time.monotonic()

    def start(self) -> None:
        self.client.start()

    def snapshot(self) -> RoomView:
        return self.client.snapshot()

    def close(self) -> None:
        self.client.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source: Any = DemoSource() if args.demo else LiveSource(args.url)
    if hasattr(source, "start"):
        source.start()
    try:
        from .renderer import run_stage

        return run_stage(args, source)
    except ImportError:
        print(
            "daykeeper-stage requires wgpu, rendercanvas and glfw. "
            "Install with: make install-stage",
            file=sys.stderr,
        )
        return 2
    except Exception as exc:  # noqa: BLE001 - TV startup must not traceback
        print(f"daykeeper-stage: {exc}", file=sys.stderr)
        return 1
    finally:
        source.close()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
