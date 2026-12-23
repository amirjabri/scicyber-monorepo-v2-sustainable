"""Small helpers that replace the pytest features used by the V1 test-suite.

``make check`` runs ``python3 -m unittest discover`` with no third-party test
runner installed, so the ported tests import these helpers instead of pytest:
``approx`` (``pytest.approx``), ``capture_output`` (``capsys``) and
``make_tmp_path`` (``tmp_path``).
"""

from __future__ import annotations

import contextlib
import io
import math
import pathlib
import tempfile
from typing import Any, Iterator


class _Approx:
    def __init__(self, expected: Any, rel: float = 1e-6, abs_tol: float = 1e-12) -> None:
        self.expected = expected
        self.rel = rel
        self.abs_tol = abs_tol

    def _close(self, other: Any) -> bool:
        if isinstance(self.expected, (list, tuple)) and isinstance(other, (list, tuple)):
            return len(self.expected) == len(other) and all(
                _Approx(e, self.rel, self.abs_tol)._close(o)
                for e, o in zip(self.expected, other)
            )
        if isinstance(self.expected, dict) and isinstance(other, dict):
            return set(self.expected) == set(other) and all(
                _Approx(self.expected[k], self.rel, self.abs_tol)._close(other[k])
                for k in self.expected
            )
        try:
            return math.isclose(
                float(other), float(self.expected), rel_tol=self.rel, abs_tol=self.abs_tol
            )
        except (TypeError, ValueError):
            return other == self.expected

    def __eq__(self, other: object) -> bool:
        return self._close(other)

    def __ne__(self, other: object) -> bool:
        return not self._close(other)

    def __repr__(self) -> str:
        return f"approx({self.expected!r})"


def approx(expected: Any, rel: float = 1e-6, abs: float = 1e-12) -> _Approx:
    return _Approx(expected, rel, abs)


class _Captured:
    def __init__(self, out: str, err: str) -> None:
        self.out = out
        self.err = err


class Capsys:
    def __init__(self, out: io.StringIO, err: io.StringIO) -> None:
        self._out = out
        self._err = err
        self._out_pos = 0
        self._err_pos = 0

    def readouterr(self) -> _Captured:
        out_all = self._out.getvalue()
        err_all = self._err.getvalue()
        captured = _Captured(out_all[self._out_pos :], err_all[self._err_pos :])
        self._out_pos = len(out_all)
        self._err_pos = len(err_all)
        return captured


@contextlib.contextmanager
def capture_output() -> Iterator[Capsys]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        yield Capsys(out, err)


def make_tmp_path() -> pathlib.Path:
    return pathlib.Path(tempfile.mkdtemp(prefix="singing_circle_test_"))


def dump_simple_yaml(value: Any, indent: int = 0) -> str:
    """Serialise the balance-config mapping subset back to YAML text."""
    pad = " " * indent
    lines: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, dict):
                lines.append(f"{pad}{key}:")
                lines.append(dump_simple_yaml(item, indent + 2))
            elif isinstance(item, (list, tuple)):
                joined = ", ".join(str(x) for x in item)
                lines.append(f"{pad}{key}: [{joined}]")
            elif isinstance(item, bool):
                lines.append(f"{pad}{key}: {'true' if item else 'false'}")
            elif isinstance(item, str):
                lines.append(f'{pad}{key}: "{item}"')
            else:
                lines.append(f"{pad}{key}: {item}")
    return "\n".join(lines)


__all__ = ["Capsys", "approx", "capture_output", "dump_simple_yaml", "make_tmp_path"]
