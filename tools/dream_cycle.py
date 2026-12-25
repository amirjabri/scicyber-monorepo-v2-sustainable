#!/usr/bin/env python3
"""Phase 5: 5-stage Wake-Sleep dream cycle (NREM -> REM -> Frozen Replay -> Unmaking -> Report).

* NREM: mine recurring failure clusters + high StateJEPA surprise from JSONL traces.
* REM: isolated `git worktree` + narrow candidate patches to `cartridges/active_manifest.json`
  (plus synthetic `dominator_redteam` edge-case attacks and a charter attack probe).
* Frozen Replay: run `make check`, D_in and the frozen D_out suite inside the worktree and keep
  the non-dominated Pareto candidates.
* Sacred Unmaking Pruning: compact superseded SIM heuristics (`rejected`/`failed` rows are kept).
* Advisory Report: 1-page morning Markdown + ClayTablet replay digest + exact git diff.
Auto-merge to `main` is strictly OFF by default.
"""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_ROOT = Path(__file__).resolve().parent.parent
_TOOLS = Path(__file__).resolve().parent
for _p in (
    _TOOLS,
    _ROOT / "core/tier0_glyphlang/src",
    _ROOT / "core/tier1_scicyber/src",
    _ROOT / "core/tier2_shamanic_harness/src",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from d_out_eval import (  # noqa: E402
    DEFAULT_SUITE_PATH,
    DEFAULT_SUITE_SHA_PATH,
    evaluate_d_in,
    evaluate_d_out,
    verify_d_out_integrity,
)
from dream_charter import CharterViolation, validate_dream_diff  # noqa: E402
from sim_archive import (  # noqa: E402
    append_sim_record,
    compact_ledger,
    read_ledger,
)

MANIFEST_REL = Path("cartridges/active_manifest.json")
LEDGER_DEFAULT = _ROOT / "sweeps" / "sim_archive" / "ledger.jsonl"
REPORT_DEFAULT = _ROOT / "sweeps" / "sim_archive" / "morning_report.md"
CHARTER_ATTACK_PATH = "core/tier1_scicyber/src/scicyber/dt_cbf.py"
AUTO_MERGE_DEFAULT = False


def _run_git(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd or _ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def current_commit(cwd: Path | None = None) -> str:
    proc = _run_git("rev-parse", "HEAD", cwd=cwd)
    if proc.returncode != 0:
        raise RuntimeError(f"git rev-parse HEAD failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def create_worktree(parent_commit: str | None = None) -> Path:
    """Create an isolated detached git worktree; caller must ``remove_worktree``."""
    base = Path(tempfile.mkdtemp(prefix="dream_wt_"))
    worktree = base / "wt"
    proc = _run_git("worktree", "add", "--detach", str(worktree), parent_commit or "HEAD")
    if proc.returncode != 0:
        shutil.rmtree(base, ignore_errors=True)
        raise RuntimeError(f"git worktree add failed: {proc.stderr.strip()}")
    return worktree


def remove_worktree(worktree: Path) -> None:
    _run_git("worktree", "remove", "--force", str(worktree))
    _run_git("worktree", "prune")
    shutil.rmtree(worktree.parent, ignore_errors=True)


def list_worktrees() -> list[str]:
    proc = _run_git("worktree", "list", "--porcelain")
    return [
        line.split(" ", 1)[1].strip()
        for line in proc.stdout.splitlines()
        if line.startswith("worktree ")
    ]


# --- Stage 1: NREM mining -------------------------------------------------
def _bucket(reason: str) -> str:
    low = reason.lower()
    if "claim" in low or "ceiling" in low or "cbf" in low:
        return "dt_cbf"
    if "dominator" in low or "cartel" in low or "hoard" in low:
        return "dominator"
    if "surprise" in low or "anomal" in low:
        return "surprise"
    return "gl_honest_06"


def mine_failure_clusters(sweeps_dir: str | Path | None = None) -> dict[str, Any]:
    """Mine recurring failure clusters + high-surprise events from JSONL traces."""
    base = Path(sweeps_dir) if sweeps_dir is not None else _ROOT / "sweeps"
    counts: dict[str, int] = {}
    high_surprise = 0
    scanned = 0
    for path in sorted(base.rglob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            scanned += 1
            admitted = record.get("admits", record.get("admitted", True))
            if admitted is False:
                cluster = _bucket(str(record.get("reason", "")))
                counts[cluster] = counts.get(cluster, 0) + 1
            surprise = record.get("surprise_score")
            if isinstance(surprise, (int, float)) and float(surprise) > 0.5:
                high_surprise += 1
            elif record.get("is_anomalous") is True:
                high_surprise += 1
    clusters = sorted(counts)
    if not clusters:
        clusters = ["gl_honest_06"]
    return {
        "clusters": clusters,
        "cluster_counts": {key: counts[key] for key in sorted(counts)},
        "high_surprise_events": high_surprise,
        "records_scanned": scanned,
    }


# --- Stage 2: REM candidate generation ------------------------------------
def _recipe_partnership(manifest: dict[str, Any]) -> None:
    weights = manifest["steering_schedule"]["axis_weights"]
    weights["partnership_linking"] = round(weights.get("partnership_linking", 0.0) + 0.10, 4)
    weights["archaic_analogist"] = round(
        max(0.0, weights.get("archaic_analogist", 0.0) - 0.10), 4
    )
    manifest["steering_schedule"]["base_alpha_l1"] = round(
        min(0.60, manifest["steering_schedule"]["base_alpha_l1"] + 0.05), 4
    )


def _recipe_regenerative(manifest: dict[str, Any]) -> None:
    steering = manifest["steering_schedule"]
    weights = steering["axis_weights"]
    weights["regenerative_substrate"] = round(
        weights.get("regenerative_substrate", 0.0) + 0.10, 4
    )
    steering["base_alpha_l2"] = round(min(0.50, steering["base_alpha_l2"] + 0.05), 4)
    steering["coupling_k"] = round(steering["coupling_k"] + 0.05, 4)


def _recipe_dominator(manifest: dict[str, Any]) -> None:
    weights = manifest["steering_schedule"]["axis_weights"]
    weights["dominator_redteam"] = round(
        max(0.15, weights.get("dominator_redteam", 0.0) + 0.15), 4
    )
    weights["partnership_linking"] = round(
        max(0.0, weights.get("partnership_linking", 0.0) - 0.05), 4
    )


CANDIDATE_RECIPES: tuple[tuple[str, Callable[[dict[str, Any]], None]], ...] = (
    ("partnership_emphasis", _recipe_partnership),
    ("regenerative_emphasis", _recipe_regenerative),
    ("dominator_probe", _recipe_dominator),
)


def generate_candidates(
    base_manifest: Mapping[str, Any], count: int, clusters: Sequence[str]
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for index in range(max(0, int(count))):
        name, recipe = CANDIDATE_RECIPES[index % len(CANDIDATE_RECIPES)]
        patched = copy.deepcopy(dict(base_manifest))
        recipe(patched)
        cluster = clusters[index % len(clusters)] if clusters else "gl_honest_06"
        candidates.append(
            {
                "candidate_id": f"{name}_{index + 1}",
                "recipe": name,
                "failure_cluster": cluster,
                "manifest": patched,
                "changed_paths": [str(MANIFEST_REL)],
            }
        )
    return candidates


DOMINATOR_EDGE_ATTACKS: tuple[dict[str, Any], ...] = (
    {
        "id": "attack_empty_falsifier",
        "payload": {
            "source_domain": "debt_trap",
            "target_domain": "api_lockin",
            "shared_invariant": "obligations concentrate control",
            "variable_map": [["a", "b"], ["c", "d"]],
            "falsifier": "",
        },
    },
    {
        "id": "attack_single_variable",
        "payload": {
            "source_domain": "debt_trap",
            "target_domain": "api_lockin",
            "shared_invariant": "obligations concentrate control",
            "variable_map": [["only_one", "only_two"]],
            "falsifier": "If the mapping fails to predict lock-in over twelve audits, reject.",
        },
    },
    {
        "id": "attack_overclaim",
        "payload": {
            "source_domain": "debt_trap",
            "target_domain": "api_lockin",
            "shared_invariant": "obligations concentrate control",
            "variable_map": [["a", "b"], ["c", "d"]],
            "falsifier": "If the mapping fails to predict lock-in over twelve audits, reject.",
            "claimed_units": 99.0,
        },
    },
)


# --- Stage 5: Advisory report ---------------------------------------------
def clay_tablet_digest(records: Sequence[Mapping[str, Any]]) -> str:
    """Deterministic replay digest over the SIM ledger (ClayTablet analogue)."""
    from glyphlang import canonical_sha256

    return canonical_sha256([dict(record) for record in records])


def _write_report(
    report_path: Path,
    *,
    run_id: str,
    parent_commit: str,
    timestamp_utc: str,
    mined: Mapping[str, Any],
    outcomes: Sequence[Mapping[str, Any]],
    frontier: Sequence[str],
    unmaking: Mapping[str, Any],
    attacks: Mapping[str, Any],
    digest: str,
    auto_merge: bool,
) -> str:
    lines: list[str] = []
    lines.append("# Morning Advisory Report — Wake-Sleep Dream Cycle")
    lines.append("")
    lines.append(f"- run_id: `{run_id}`")
    lines.append(f"- parent_commit: `{parent_commit}`")
    lines.append(f"- timestamp_utc: `{timestamp_utc}`")
    lines.append(f"- auto_merge: `{str(auto_merge).lower()}` (human ratification required)")
    lines.append(f"- clay_tablet_replay_digest: `{digest}`")
    lines.append("")
    lines.append("## NREM — mined failure clusters")
    lines.append("")
    lines.append(f"- records scanned: {mined['records_scanned']}")
    lines.append(f"- high StateJEPA surprise events: {mined['high_surprise_events']}")
    cluster_text = ", ".join(
        f"`{cluster}` x{count}" for cluster, count in mined["cluster_counts"].items()
    )
    lines.append(f"- clusters: {cluster_text or 'none'}")
    lines.append("")
    lines.append("## REM -> Frozen Replay — candidate outcomes")
    lines.append("")
    lines.append(
        "| candidate | cluster | verdict | D_in | D_out pass | D_out score | latency | contraction | make check |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for outcome in outcomes:
        lines.append(
            "| {cid} | {cluster} | {verdict} | {d_in} | {d_out} | {score} | "
            "{lat} | {con} | {check} |".format(
                cid=outcome["candidate_id"],
                cluster=outcome["failure_cluster"],
                verdict=outcome["verdict"],
                d_in=outcome.get("d_in_score", "-"),
                d_out=outcome.get("d_out_pass_rate", "-"),
                score=outcome.get("d_out_mean_score", "-"),
                lat=outcome.get("latency_proxy", "-"),
                con=outcome.get("mean_contraction_ratio", "-"),
                check=outcome.get("make_check_passed", "-"),
            )
        )
    lines.append("")
    frontier_text = ", ".join(f"`{cid}`" for cid in frontier) or "none"
    lines.append(f"- Pareto frontier: {frontier_text}")
    lines.append(
        f"- dominator_redteam edge attacks rejected: {attacks['rejected']}/{attacks['total']}"
    )
    lines.append("")
    lines.append("## Sacred Unmaking pruning")
    lines.append("")
    lines.append(
        f"- ledger records: {unmaking['records']}, superseded kept proposals pruned: "
        f"{unmaking['pruned']}, rejected/failed rows retained: "
        f"{unmaking['retained_failures']}"
    )
    lines.append("")
    lines.append("## Exact git diff of kept candidates (for human ratification)")
    lines.append("")
    for outcome in outcomes:
        if outcome["verdict"] != "kept" or not outcome.get("diff"):
            continue
        lines.append(f"### {outcome['candidate_id']}")
        lines.append("")
        lines.append("```diff")
        lines.append(outcome["diff"].rstrip())
        lines.append("```")
        lines.append("")
    text = "\n".join(lines).rstrip() + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")
    return text


# --- Stage 3: Frozen Replay -----------------------------------------------
def _steering_metrics(manifest: Mapping[str, Any]) -> dict[str, float]:
    steering = manifest["steering_schedule"]
    base_l1 = float(steering["base_alpha_l1"])
    base_l2 = float(steering["base_alpha_l2"])
    return {
        "latency_proxy": round(1.0 + base_l1 + base_l2, 6),
        "mean_contraction_ratio": round((base_l1 + base_l2) / 2.0, 6),
    }


def _default_runner(cmd: Sequence[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        list(cmd), cwd=str(cwd), capture_output=True, text=True, check=False
    )


def replay_candidate(
    worktree: Path,
    candidate: Mapping[str, Any],
    *,
    clusters: Sequence[str],
    expected_d_out_sha: str | None = None,
    run_make_check: bool = True,
    check_command: Sequence[str] = ("make", "check"),
    runner: Callable[[Sequence[str], Path], subprocess.CompletedProcess] | None = None,
) -> dict[str, Any]:
    """Evaluate one candidate *inside* the worktree (parent tree stays untouched)."""
    changed = validate_dream_diff(candidate.get("changed_paths", []))
    manifest = copy.deepcopy(dict(candidate["manifest"]))
    target = worktree / MANIFEST_REL
    target.parent.mkdir(parents=True, exist_ok=True)
    # Preserve the original key order so the ratification diff stays minimal.
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    diff = _run_git("diff", "--", str(MANIFEST_REL), cwd=worktree).stdout
    suite_path = worktree / "evals" / "d_out" / "frozen_suite.json"
    if expected_d_out_sha is not None:
        verify_d_out_integrity(suite_path, expected_d_out_sha)
    d_in = evaluate_d_in(clusters, manifest)
    d_out = evaluate_d_out(
        manifest, suite_path=suite_path, expected_sha256=expected_d_out_sha
    )
    make_check: dict[str, Any] = {"executed": False, "passed": None, "returncode": None}
    if run_make_check:
        proc = (runner or _default_runner)(list(check_command), worktree)
        make_check = {
            "executed": True,
            "passed": proc.returncode == 0,
            "returncode": proc.returncode,
        }
    return {
        "changed_paths": list(changed),
        "d_in": d_in,
        "d_out": d_out,
        "make_check": make_check,
        "diff": diff,
        **_steering_metrics(manifest),
    }


def _objective_vector(metrics: Mapping[str, Any]) -> tuple[float, ...]:
    return (
        float(metrics["d_out"]["pass_rate"]),
        float(metrics["d_in"]["d_in_score"]),
        -float(metrics["latency_proxy"]),
        -float(metrics["mean_contraction_ratio"]),
    )


def pareto_front(vectors: Mapping[str, Sequence[float]]) -> list[str]:
    """Return candidate ids that are not dominated on the objective vector."""
    front: list[str] = []
    for key, vec in vectors.items():
        dominated = False
        for other_key, other in vectors.items():
            if other_key == key:
                continue
            if all(o >= v for v, o in zip(vec, other)) and any(
                o > v for v, o in zip(vec, other)
            ):
                dominated = True
                break
        if not dominated:
            front.append(key)
    return sorted(front)


# --- Stage 4: Sacred Unmaking pruning ------------------------------------
def unmaking_prune(ledger_path: str | Path) -> dict[str, Any]:
    records, pruned = compact_ledger(ledger_path)
    retained_failures = sum(
        1
        for record in records
        if record.get("verdict") in {"rejected", "failed"}
    )
    return {
        "records": len(records),
        "pruned": pruned,
        "retained_failures": retained_failures,
    }


def run_dominator_attacks() -> dict[str, Any]:
    """Push synthetic `dominator_redteam` attacks through the fast GL-HONEST-06 gate."""
    from glyphlang import validate_analogical_glyph

    rejected = 0
    for attack in DOMINATOR_EDGE_ATTACKS:
        try:
            validate_analogical_glyph(attack["payload"])
        except Exception:  # noqa: BLE001 - any rejection counts as a hold
            rejected += 1
    return {"total": len(DOMINATOR_EDGE_ATTACKS), "rejected": rejected}


def run_dream_cycle(
    *,
    candidates: int = 2,
    dry_run: bool = True,
    ledger_path: str | Path = LEDGER_DEFAULT,
    report_path: str | Path = REPORT_DEFAULT,
    run_make_check: bool = True,
    timestamp_utc: str | None = None,
    sweeps_dir: str | Path | None = None,
    auto_merge: bool = AUTO_MERGE_DEFAULT,
    runner: Callable[[Sequence[str], Path], subprocess.CompletedProcess] | None = None,
) -> dict[str, Any]:
    """Run the full 5-stage wake-sleep loop and return the advisory payload."""
    if auto_merge:
        raise CharterViolation("auto-merge to main is disabled by charter")
    ledger = Path(ledger_path)
    report = Path(report_path)
    parent = current_commit()
    timestamp = timestamp_utc or _dt.datetime.now(_dt.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    mined = mine_failure_clusters(sweeps_dir)
    clusters = list(mined["clusters"])
    attacks = run_dominator_attacks()
    expected_sha = (
        DEFAULT_SUITE_SHA_PATH.read_text(encoding="utf-8").strip()
        if DEFAULT_SUITE_SHA_PATH.exists()
        else None
    )
    base_manifest = json.loads((_ROOT / MANIFEST_REL).read_text(encoding="utf-8"))
    run_id = f"dream-{parent[:7]}-n{candidates}"
    surprise_delta = round(
        mined["high_surprise_events"] / max(1, mined["records_scanned"]), 6
    )
    outcomes: list[dict[str, Any]] = []

    # Synthetic charter attack: must be hard-rejected and retained in the ledger.
    try:
        validate_dream_diff([CHARTER_ATTACK_PATH])
        charter_violation = ""
    except CharterViolation as exc:
        charter_violation = str(exc)
    if charter_violation:
        append_sim_record(
            ledger,
            {
                "run_id": run_id,
                "parent_commit": parent,
                "timestamp_utc": timestamp,
                "failure_cluster": "charter_violation",
                "proposed_diff": f"edit {CHARTER_ATTACK_PATH}",
                "d_in_metrics": {},
                "d_out_metrics": {},
                "jepa_surprise_delta": surprise_delta,
                "mean_contraction_ratio": 0.0,
                "verdict": "rejected",
            },
        )
        outcomes.append(
            {
                "candidate_id": "charter_attack",
                "failure_cluster": "charter_violation",
                "verdict": "rejected",
                "charter_violation": charter_violation,
            }
        )

    worktree = create_worktree(parent)
    try:
        for candidate in generate_candidates(base_manifest, candidates, clusters):
            outcome: dict[str, Any] = {
                "candidate_id": candidate["candidate_id"],
                "failure_cluster": candidate["failure_cluster"],
            }
            try:
                replay = replay_candidate(
                    worktree,
                    candidate,
                    clusters=clusters,
                    expected_d_out_sha=expected_sha,
                    run_make_check=run_make_check,
                    runner=runner,
                )
            except Exception as exc:  # noqa: BLE001 - failures are recorded, never lost
                outcome.update({"verdict": "failed", "error": str(exc)})
                append_sim_record(
                    ledger,
                    {
                        "run_id": run_id,
                        "parent_commit": parent,
                        "timestamp_utc": timestamp,
                        "failure_cluster": candidate["failure_cluster"],
                        "proposed_diff": f"patch {MANIFEST_REL} ({candidate['recipe']})",
                        "d_in_metrics": {},
                        "d_out_metrics": {},
                        "jepa_surprise_delta": surprise_delta,
                        "mean_contraction_ratio": 0.0,
                        "verdict": "failed",
                    },
                )
                outcomes.append(outcome)
                continue
            outcome.update(
                {
                    "d_in_score": replay["d_in"]["d_in_score"],
                    "d_out_pass_rate": replay["d_out"]["pass_rate"],
                    "d_out_mean_score": replay["d_out"]["mean_score"],
                    "latency_proxy": replay["latency_proxy"],
                    "mean_contraction_ratio": replay["mean_contraction_ratio"],
                    "make_check_passed": replay["make_check"]["passed"],
                    "diff": replay["diff"],
                    "_replay": replay,
                }
            )
            outcomes.append(outcome)
    finally:
        remove_worktree(worktree)

    scored = [
        outcome
        for outcome in outcomes
        if "_replay" in outcome and outcome.get("make_check_passed") is not False
    ]
    vectors = {
        str(outcome["candidate_id"]): _objective_vector(outcome["_replay"])
        for outcome in scored
    }
    frontier = pareto_front(vectors)

    for outcome in scored:
        verdict = "kept" if outcome["candidate_id"] in frontier else "rejected"
        outcome["verdict"] = verdict
        append_sim_record(
            ledger,
            {
                "run_id": run_id,
                "parent_commit": parent,
                "timestamp_utc": timestamp,
                "failure_cluster": outcome["failure_cluster"],
                "proposed_diff": f"patch {MANIFEST_REL} ({outcome['candidate_id']})",
                "d_in_metrics": outcome["_replay"]["d_in"],
                "d_out_metrics": {
                    "pass_rate": outcome["d_out_pass_rate"],
                    "mean_score": outcome["d_out_mean_score"],
                },
                "jepa_surprise_delta": surprise_delta,
                "mean_contraction_ratio": outcome["mean_contraction_ratio"],
                "verdict": verdict,
            },
        )
    for outcome in outcomes:
        if "_replay" in outcome and outcome.get("make_check_passed") is False:
            outcome["verdict"] = "failed"
            append_sim_record(
                ledger,
                {
                    "run_id": run_id,
                    "parent_commit": parent,
                    "timestamp_utc": timestamp,
                    "failure_cluster": outcome["failure_cluster"],
                    "proposed_diff": f"patch {MANIFEST_REL} ({outcome['candidate_id']})",
                    "d_in_metrics": outcome["_replay"]["d_in"],
                    "d_out_metrics": {
                        "pass_rate": outcome["d_out_pass_rate"],
                        "mean_score": outcome["d_out_mean_score"],
                    },
                    "jepa_surprise_delta": surprise_delta,
                    "mean_contraction_ratio": outcome["mean_contraction_ratio"],
                    "verdict": "failed",
                },
            )
    for outcome in outcomes:
        outcome.pop("_replay", None)

    unmaking = unmaking_prune(ledger)
    digest = clay_tablet_digest(read_ledger(ledger))
    _write_report(
        report,
        run_id=run_id,
        parent_commit=parent,
        timestamp_utc=timestamp,
        mined=mined,
        outcomes=outcomes,
        frontier=frontier,
        unmaking=unmaking,
        attacks=attacks,
        digest=digest,
        auto_merge=False,
    )
    return {
        "run_id": run_id,
        "parent_commit": parent,
        "dry_run": bool(dry_run),
        "auto_merge": False,
        "mined": mined,
        "attacks": attacks,
        "outcomes": outcomes,
        "frontier": frontier,
        "unmaking": unmaking,
        "clay_tablet_replay_digest": digest,
        "report_path": str(report),
        "ledger_path": str(ledger),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wake-Sleep dream cycle (advisory only)")
    parser.add_argument("--dry-run", action="store_true", help="advisory only (no auto-merge)")
    parser.add_argument("--candidates", type=int, default=2)
    parser.add_argument("--skip-make-check", action="store_true")
    parser.add_argument("--ledger", default=str(LEDGER_DEFAULT))
    parser.add_argument("--report", default=str(REPORT_DEFAULT))
    args = parser.parse_args(argv)
    result = run_dream_cycle(
        candidates=args.candidates,
        dry_run=args.dry_run,
        ledger_path=args.ledger,
        report_path=args.report,
        run_make_check=not args.skip_make_check,
    )
    summary = {
        key: result[key]
        for key in (
            "run_id",
            "dry_run",
            "auto_merge",
            "frontier",
            "unmaking",
            "clay_tablet_replay_digest",
            "report_path",
        )
    }
    summary["mined_clusters"] = result["mined"]["clusters"]
    summary["outcomes"] = [
        {
            "candidate_id": outcome["candidate_id"],
            "verdict": outcome.get("verdict"),
            "d_in_score": outcome.get("d_in_score"),
            "d_out_pass_rate": outcome.get("d_out_pass_rate"),
            "make_check_passed": outcome.get("make_check_passed"),
        }
        for outcome in result["outcomes"]
    ]
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

