"""Package-data WGSL resources, loaded only via ``importlib.resources``."""

from __future__ import annotations

from importlib.resources import files

SHADER_NAMES: tuple[str, ...] = (
    "kene_sim",
    "fractal",
    "ritual_overlay",
    "bloom_tonemap",
)

#: Phase-4 additive shader names; kept out of ``SHADER_NAMES`` for compatibility.
OPTIONAL_SHADER_NAMES: tuple[str, ...] = ("glyph_lexicon",)


def load(name: str) -> str:
    """Return one WGSL source verbatim."""
    if name not in SHADER_NAMES:
        raise KeyError(f"unknown shader {name!r}")
    return (files("singing_circle.stage.shaders") / f"{name}.wgsl").read_text(
        encoding="utf-8"
    )


def load_optional(name: str) -> str:
    """Return one optional (additive) WGSL source verbatim."""
    if name not in OPTIONAL_SHADER_NAMES:
        raise KeyError(f"unknown optional shader {name!r}")
    return (files("singing_circle.stage.shaders") / f"{name}.wgsl").read_text(
        encoding="utf-8"
    )


def load_glyph_lexicon() -> str:
    """Phase-4 additive Tier-3 Glyph Lexicon WGSL source."""
    return load_optional("glyph_lexicon")


def load_all() -> dict[str, str]:
    return {name: load(name) for name in SHADER_NAMES}


__all__ = [
    "OPTIONAL_SHADER_NAMES",
    "SHADER_NAMES",
    "load",
    "load_all",
    "load_glyph_lexicon",
    "load_optional",
]
