"""The frozen balance configuration, loaded and validated (Tier 2).

``.clinerules`` forbids hardcoding ecological, social or meme constants in Python,
so every number the simulation reads comes through :func:`load_balance_config`.
The loader fails loudly and *by name* when a key is missing, because a silently
defaulted ``spoilage_rate`` would change the world without changing any file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Contract version this loader understands.
SCHEMA_VERSION = "1.0"


class ConfigError(ValueError):
    """The balance configuration is missing a key or carries a wrong schema."""


def _default_path() -> Path:
    """Walk up from this module to find ``configs/balance_v1.yaml``."""
    here = Path(__file__).resolve()
    for parent in list(here.parents)[:8]:
        candidate = parent / "configs" / "balance_v1.yaml"
        if candidate.is_file():
            return candidate
    return here.parents[4] / "configs" / "balance_v1.yaml"


DEFAULT_PATH = _default_path()


@dataclass(frozen=True)
class Ecology:
    """Biome dynamics: logistic regrowth behind an Allee cliff, and spoilage."""

    allee_cliff: float
    regrowth_rate: float
    carrying_capacity: float
    spoilage_rate: float
    harvest_rate: float
    famine_threshold: float


@dataclass(frozen=True)
class Social:
    """Trust dynamics: asymmetry penalty, ego erosion, feast healing."""

    fiedler_cut_threshold: float
    ego_drift_rate: float
    feast_trust_gain: float
    hoard_asymmetry_penalty: float


@dataclass(frozen=True)
class Meme:
    """Replicator step, diffusion and the Wayeb' synergy boost."""

    replicator_dt: float
    inter_biome_diffusion: float
    wayeb_synergy_boost: float


@dataclass(frozen=True)
class Relief:
    """Open-hearth relief: how much a donor gives, and what it keeps."""

    relief_rate: float
    header_keep: float


@dataclass(frozen=True)
class MemeFitness:
    """Fitness bonuses that make feast and vaulting norms compete."""

    feast_surplus_bonus: float
    vault_full_bonus: float
    baseline: float


@dataclass(frozen=True)
class Covenant:
    """Compatibility of clashing norms, before and after synthesis."""

    clash_compatibility: float
    sacred_compatibility: float
    clash_threshold: float


@dataclass(frozen=True)
class Circle:
    """The Singing Circle analyzer and its trust coefficients.

    These are balance data, so they live in ``configs/balance_v1.yaml`` and are
    loaded here rather than hardcoded in Tier 3.
    """

    window_beats: int
    interlock_gap_min: int
    interlock_gap_max: int
    interlock_optimal_min: int
    interlock_optimal_max: int
    interlock_grace_beats: int
    interlock_grace_weight: float
    complementary_steps: tuple[int, ...]
    fracture_density: float
    habit_entropy_max: float
    dominance_threshold: float
    damping_balance_max: float
    damping_depth: float
    damping_min_gain: float
    interlock_trust_gain: float
    fracture_trust_penalty: float
    dominance_trust_penalty: float
    warn_trust_gain: float
    bridge_gain: float
    max_notes_per_seat_per_window: int
    max_glyphs_per_seat_per_window: int
    draft_full_trust: float
    draft_rhythm_trust: float
    stage_max_updates_per_window: int
    trickster_dominance_threshold: float
    trickster_habit_trigger: bool
    trickster_injected_steps: int


@dataclass(frozen=True)
class Concrescence:
    """Pillar weights and the Trecena gate thresholds."""

    weights: tuple[float, float, float, float]
    ema_alpha: float
    trecena_min_positive_days: int
    trecena_min_net_growth: float
    trecena_min_d_eff: float


@dataclass(frozen=True)
class MonteCarlo:
    """Acceptable survival and crisis bands for the balance regression."""

    min_survival_rate: float
    max_survival_rate: float
    min_crisis_rate: float
    max_crisis_rate: float


@dataclass(frozen=True)
class BalanceConfig:
    """Every tuning constant the simulation is allowed to read."""

    schema_version: str
    preset_name: str
    ecology: Ecology
    social: Social
    meme: Meme
    relief: Relief
    meme_fitness: MemeFitness
    covenant: Covenant
    circle: Circle
    concrescence: Concrescence
    monte_carlo: MonteCarlo


def _section(document: dict[str, Any], name: str) -> dict[str, Any]:
    section = document.get(name)
    if not isinstance(section, dict):
        raise ConfigError(f"missing section {name!r} in the balance configuration")
    return section


def _number(document: dict[str, Any], key: str, where: str) -> float:
    if key not in document:
        raise ConfigError(f"missing key {key!r} in section {where!r}")
    try:
        return float(document[key])
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"key {key!r} in {where!r} must be a number") from exc


def _integer(document: dict[str, Any], key: str, where: str) -> int:
    return int(_number(document, key, where))


def _flag(document: dict[str, Any], key: str, where: str) -> bool:
    if key not in document:
        raise ConfigError(f"missing key {key!r} in section {where!r}")
    value = document[key]
    if not isinstance(value, bool):
        raise ConfigError(f"key {key!r} in {where!r} must be a boolean")
    return value


def _trickster_steps(section: dict[str, Any]) -> int:
    """Read the injected-step count, bounded to the designed ``2..3`` window."""
    steps = _integer(section, "trickster_injected_steps", "circle")
    if not 2 <= steps <= 3:
        raise ConfigError("circle.trickster_injected_steps must be 2 or 3")
    return steps


def _parse_scalar(raw: str) -> Any:
    """Parse one scalar / inline ``[a, b]`` list from the balance YAML subset."""
    text = raw.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        return text[1:-1]
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    lowered = text.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    if lowered in ("null", "~", ""):
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def _load_yaml_subset(text: str) -> Any:
    """Parse the nested-mapping / scalar / inline-list subset used by ``balance_v1.yaml``.

    Pure standard-library replacement for ``yaml.safe_load`` so the app imports
    and the test-suite run without PyYAML installed.  Full-line ``#`` comments
    and blank lines are ignored; anything else must be a ``key: value`` mapping
    entry (a trailing ``:`` opens a nested mapping).
    """
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            raise ConfigError(
                f"balance configuration line {lineno} is not a mapping entry"
            )
        indent = len(line) - len(line.lstrip(" "))
        key, _, raw_value = stripped.partition(":")
        key = key.strip()
        if not key:
            raise ConfigError(f"balance configuration line {lineno} has an empty key")
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        value = raw_value.strip()
        if value == "":
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(value)
    return root


def load_balance_config(path: Path | str | None = None) -> BalanceConfig:
    """Load and validate ``configs/balance_v1.yaml``.

    Args:
        path: optional override; defaults to the repository's balance file.

    Returns:
        A frozen :class:`BalanceConfig`.

    Raises:
        ConfigError: if the file is unreadable, the schema version differs, a
            section is absent, or a key is missing or not numeric. The message
            names the offending key.
    """
    target = Path(path) if path is not None else DEFAULT_PATH
    try:
        document = _load_yaml_subset(target.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read balance configuration at {target}") from exc
    if not isinstance(document, dict):
        raise ConfigError(f"balance configuration at {target} is not a mapping")

    version = document.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ConfigError(
            f"schema_version {version!r} is not the frozen {SCHEMA_VERSION!r}"
        )

    def _ecology() -> Ecology:
        section = _section(document, "ecology")
        return Ecology(
            allee_cliff=_number(section, "allee_cliff", "ecology"),
            regrowth_rate=_number(section, "regrowth_rate", "ecology"),
            carrying_capacity=_number(section, "carrying_capacity", "ecology"),
            spoilage_rate=_number(section, "spoilage_rate", "ecology"),
            harvest_rate=_number(section, "harvest_rate", "ecology"),
            famine_threshold=_number(section, "famine_threshold", "ecology"),
        )

    def _social() -> Social:
        section = _section(document, "social")
        return Social(
            fiedler_cut_threshold=_number(section, "fiedler_cut_threshold", "social"),
            ego_drift_rate=_number(section, "ego_drift_rate", "social"),
            feast_trust_gain=_number(section, "feast_trust_gain", "social"),
            hoard_asymmetry_penalty=_number(
                section, "hoard_asymmetry_penalty", "social"
            ),
        )

    def _meme() -> Meme:
        section = _section(document, "meme_ecology")
        return Meme(
            replicator_dt=_number(section, "replicator_dt", "meme_ecology"),
            inter_biome_diffusion=_number(
                section, "inter_biome_diffusion", "meme_ecology"
            ),
            wayeb_synergy_boost=_number(
                section, "wayeb_synergy_boost", "meme_ecology"
            ),
        )

    def _relief() -> Relief:
        section = _section(document, "relief")
        return Relief(
            relief_rate=_number(section, "relief_rate", "relief"),
            header_keep=_number(section, "header_keep", "relief"),
        )

    def _meme_fitness() -> MemeFitness:
        section = _section(document, "meme_fitness")
        return MemeFitness(
            feast_surplus_bonus=_number(
                section, "feast_surplus_bonus", "meme_fitness"
            ),
            vault_full_bonus=_number(section, "vault_full_bonus", "meme_fitness"),
            baseline=_number(section, "baseline", "meme_fitness"),
        )

    def _covenant() -> Covenant:
        section = _section(document, "covenant")
        return Covenant(
            clash_compatibility=_number(
                section, "clash_compatibility", "covenant"
            ),
            sacred_compatibility=_number(
                section, "sacred_compatibility", "covenant"
            ),
            clash_threshold=_number(section, "clash_threshold", "covenant"),
        )

    def _circle() -> Circle:
        section = _section(document, "circle")
        raw_steps = section.get("complementary_steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            raise ConfigError(
                "circle.complementary_steps must be a non-empty list of integers"
            )
        return Circle(
            window_beats=_integer(section, "window_beats", "circle"),
            interlock_gap_min=_integer(section, "interlock_gap_min", "circle"),
            interlock_gap_max=_integer(section, "interlock_gap_max", "circle"),
            interlock_optimal_min=_integer(section, "interlock_optimal_min", "circle"),
            interlock_optimal_max=_integer(section, "interlock_optimal_max", "circle"),
            interlock_grace_beats=_integer(section, "interlock_grace_beats", "circle"),
            interlock_grace_weight=_number(section, "interlock_grace_weight", "circle"),
            complementary_steps=tuple(int(step) for step in raw_steps),
            fracture_density=_number(section, "fracture_density", "circle"),
            habit_entropy_max=_number(section, "habit_entropy_max", "circle"),
            dominance_threshold=_number(section, "dominance_threshold", "circle"),
            damping_balance_max=_number(section, "damping_balance_max", "circle"),
            damping_depth=_number(section, "damping_depth", "circle"),
            damping_min_gain=_number(section, "damping_min_gain", "circle"),
            interlock_trust_gain=_number(section, "interlock_trust_gain", "circle"),
            fracture_trust_penalty=_number(section, "fracture_trust_penalty", "circle"),
            dominance_trust_penalty=_number(
                section, "dominance_trust_penalty", "circle"
            ),
            warn_trust_gain=_number(section, "warn_trust_gain", "circle"),
            bridge_gain=_number(section, "bridge_gain", "circle"),
            max_notes_per_seat_per_window=_integer(
                section, "max_notes_per_seat_per_window", "circle"
            ),
            max_glyphs_per_seat_per_window=_integer(
                section, "max_glyphs_per_seat_per_window", "circle"
            ),
            draft_full_trust=_number(section, "draft_full_trust", "circle"),
            draft_rhythm_trust=_number(section, "draft_rhythm_trust", "circle"),
            stage_max_updates_per_window=_integer(
                section, "stage_max_updates_per_window", "circle"
            ),
            trickster_dominance_threshold=_number(
                section, "trickster_dominance_threshold", "circle"
            ),
            trickster_habit_trigger=_flag(section, "trickster_habit_trigger", "circle"),
            trickster_injected_steps=_trickster_steps(section),
        )

    def _concrescence() -> Concrescence:
        section = _section(document, "concrescence")
        raw_weights = section.get("weights")
        if not isinstance(raw_weights, list) or len(raw_weights) != 4:
            raise ConfigError("concrescence.weights must be a list of four numbers")
        return Concrescence(
            weights=(
                float(raw_weights[0]),
                float(raw_weights[1]),
                float(raw_weights[2]),
                float(raw_weights[3]),
            ),
            ema_alpha=_number(section, "ema_alpha", "concrescence"),
            trecena_min_positive_days=_integer(
                section, "trecena_min_positive_days", "concrescence"
            ),
            trecena_min_net_growth=_number(
                section, "trecena_min_net_growth", "concrescence"
            ),
            trecena_min_d_eff=_number(
                section, "trecena_min_d_eff", "concrescence"
            ),
        )

    def _targets() -> MonteCarlo:
        section = _section(document, "monte_carlo_targets")
        return MonteCarlo(
            min_survival_rate=_number(section, "min_survival_rate", "monte_carlo_targets"),
            max_survival_rate=_number(section, "max_survival_rate", "monte_carlo_targets"),
            min_crisis_rate=_number(section, "min_crisis_rate", "monte_carlo_targets"),
            max_crisis_rate=_number(section, "max_crisis_rate", "monte_carlo_targets"),
        )

    # Built in document order, so a truncated file reports its earliest gap.
    return BalanceConfig(
        schema_version=str(version),
        preset_name=str(document.get("preset_name", "")),
        ecology=_ecology(),
        social=_social(),
        meme=_meme(),
        relief=_relief(),
        meme_fitness=_meme_fitness(),
        covenant=_covenant(),
        circle=_circle(),
        concrescence=_concrescence(),
        monte_carlo=_targets(),
    )


__all__ = [
    "DEFAULT_PATH",
    "SCHEMA_VERSION",
    "BalanceConfig",
    "Circle",
    "Concrescence",
    "ConfigError",
    "Covenant",
    "Ecology",
    "Meme",
    "MemeFitness",
    "MonteCarlo",
    "Relief",
    "Social",
    "load_balance_config",
]
