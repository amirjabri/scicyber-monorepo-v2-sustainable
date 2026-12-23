#!/usr/bin/env python3
"""AST boundary and determinism enforcer for scicyber-monorepo.

Enforces:
  1. Strict downward imports across core/tier0_glyphlang, core/tier1_scicyber, core/tier2_shamanic_harness.
  2. Zero cross-app imports across sibling folders in apps/.
  3. Zero nondeterministic or IO modules inside core/*/src.
  4. Zero bare set literal or set() iteration inside core/*/src.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

BANNED_CORE_MODULES = frozenset(
    {
        "random",
        "time",
        "threading",
        "multiprocessing",
        "importlib",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "asyncio",
        "os",
        "pathlib",
        "shutil",
        "tempfile",
    }
)

STDLIB_NAMES = getattr(sys, "stdlib_module_names", frozenset())

TIER_ALLOWED_INTERNAL = {
    "tier0_glyphlang": frozenset({"glyphlang"}),
    "tier1_scicyber": frozenset({"glyphlang", "scicyber"}),
    "tier2_shamanic_harness": frozenset({"glyphlang", "scicyber", "shamanic_engine"}),
}


def _imported_roots(tree: ast.AST) -> list[tuple[int, str]]:
    roots: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.append((node.lineno, alias.name.split(".")[0]))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                roots.append((node.lineno, node.module.split(".")[0]))
    return roots


def _check_bare_set_iteration(tree: ast.AST, path: Path) -> list[str]:
    violations: list[str] = []
    set_vars: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            is_set_rhs = isinstance(node.value, ast.Set) or (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "set"
            )
            if is_set_rhs:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        set_vars.add(target.id)
        if isinstance(node, ast.For):
            it = node.iter
            bad = (
                isinstance(it, ast.Set)
                or (
                    isinstance(it, ast.Call)
                    and isinstance(it.func, ast.Name)
                    and it.func.id == "set"
                )
                or (isinstance(it, ast.Name) and it.id in set_vars)
            )
            if bad:
                violations.append(
                    f"{path}:{node.lineno}: bare set iteration banned in core/ (use stable_set or sorted)"
                )
    return violations


def lint_repo(repo_root: Path) -> list[str]:
    violations: list[str] = []

    core_dir = repo_root / "core"
    if core_dir.exists():
        for tier_name, allowed_internal in TIER_ALLOWED_INTERNAL.items():
            src_dir = core_dir / tier_name / "src"
            if not src_dir.exists():
                continue
            for py_file in sorted(src_dir.rglob("*.py")):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for lineno, root in _imported_roots(tree):
                    if root in BANNED_CORE_MODULES:
                        violations.append(
                            f"{py_file}:{lineno}: banned nondeterministic/IO module '{root}' in {tier_name}"
                        )
                    elif root not in allowed_internal and root not in STDLIB_NAMES:
                        violations.append(
                            f"{py_file}:{lineno}: forbidden import '{root}' in {tier_name} "
                            f"(allowed internal: {sorted(allowed_internal)})"
                        )
                violations.extend(_check_bare_set_iteration(tree, py_file))

    apps_dir = repo_root / "apps"
    if apps_dir.exists():
        app_dirs = [p for p in sorted(apps_dir.iterdir()) if p.is_dir()]
        app_pkg_map: dict[Path, list[str]] = {}
        for app_dir in app_dirs:
            src_dir = app_dir / "src"
            if src_dir.exists():
                pkgs = [p.name for p in sorted(src_dir.iterdir()) if p.is_dir()]
                app_pkg_map[app_dir] = pkgs
            else:
                app_pkg_map[app_dir] = [app_dir.name.replace("-", "_")]

        for app_dir in app_dirs:
            sibling_pkgs = {
                pkg
                for other_dir, pkgs in app_pkg_map.items()
                if other_dir != app_dir
                for pkg in pkgs
            }
            for py_file in sorted(app_dir.rglob("*.py")):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for lineno, root in _imported_roots(tree):
                    if root in sibling_pkgs:
                        violations.append(
                            f"{py_file}:{lineno}: cross-app Tier 3 import '{root}' forbidden"
                        )

    return violations


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    violations = lint_repo(repo_root)
    if violations:
        print("AST LINT FAILED:")
        for v in violations:
            print(f"  - {v}")
        return 1
    print("AST LINT PASSED: Tier 0-2 purity and Tier 3 isolation verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
