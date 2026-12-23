"""Static browser assets for the M5 client, loaded once at startup.

The hub serves one frozen snapshot of ``apps/singing-circle/web``. Every asset
is UTF-8 text (HTML, JSON, SVG); binary assets and audio files are deliberately
absent, so a missing, oversized or mis-encoded file degrades to ``None`` and the
server answers 503 instead of taking down the WebSocket hub.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

#: Refuse an accidental bundle or log file masquerading as a client asset.
MAX_ASSET_BYTES = 512 * 1024

_ASSETS: tuple[tuple[str, str], ...] = (
    ("index", "index.html"),
    ("manifest", "manifest.json"),
    ("icon", "icon.svg"),
)


@dataclass(frozen=True)
class WebAssets:
    """The frozen text of the client's three same-origin assets."""

    index: str | None
    manifest: str | None
    icon: str | None

    @property
    def ready(self) -> bool:
        """Whether the client HTML is present and safe to serve."""
        return self.index is not None


def _read(path: Path) -> str | None:
    """Read one UTF-8 text asset, or return ``None`` if it is unusable."""
    if not path.is_file():
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) > MAX_ASSET_BYTES:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def load_web_assets(web_dir: Path) -> WebAssets:
    """Load the client's three assets from ``web_dir`` (never raises)."""
    root = Path(web_dir)
    values = {name: _read(root / filename) for name, filename in _ASSETS}
    return WebAssets(
        index=values["index"],
        manifest=values["manifest"],
        icon=values["icon"],
    )


def default_web_dir() -> Path:
    """The source-tree ``apps/singing-circle/web`` directory."""
    return Path(__file__).resolve().parents[3] / "web"


__all__ = ["MAX_ASSET_BYTES", "WebAssets", "default_web_dir", "load_web_assets"]
