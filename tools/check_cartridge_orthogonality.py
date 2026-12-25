#!/usr/bin/env python3
"""Print the pairwise cosine-similarity matrix of cartridge steering vectors.

Reads ``sweeps/cartridges/*.pt`` (one per cartridge), averages each vector
across layers 8..20 and reports the cosine matrix so the four partnership
cartridges can be checked for overlap before steering experiments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    import torch
except ImportError as exc:  # pragma: no cover - environment probe
    print(json.dumps({"ok": False, "reason": f"missing torch: {exc}"}))
    raise SystemExit(2)

LAYER_START = 8
LAYER_END = 20


def load_cartridge(path: Path) -> dict[int, "torch.Tensor"]:
    raw = torch.load(path, map_location="cpu", weights_only=True)
    return {
        int(key): value
        for key, value in raw.items()
        if LAYER_START <= int(key) <= LAYER_END
    }


def mean_vector(vectors: dict[int, "torch.Tensor"]) -> "torch.Tensor":
    stacked = torch.stack(
        [vec.detach().reshape(-1).to(torch.float32) for _k, vec in sorted(vectors.items())]
    )
    mean = stacked.mean(dim=0)
    return mean / mean.norm().clamp_min(1e-9)


def cosine(a: "torch.Tensor", b: "torch.Tensor") -> float:
    return float(torch.dot(a, b).clamp(-1.0, 1.0).item())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cartridges-dir", type=Path, default=Path("sweeps/cartridges")
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    files = sorted(args.cartridges_dir.glob("*.pt"))
    if not files:
        print(
            json.dumps(
                {
                    "ok": False,
                    "reason": f"no .pt cartridges in {args.cartridges_dir} (run extract_ouro_cvec.py)",
                },
                sort_keys=True,
            )
        )
        return 2

    names: list[str] = []
    vectors: dict[str, "torch.Tensor"] = {}
    for path in files:
        loaded = load_cartridge(path)
        if not loaded:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "reason": f"{path} has no layers {LAYER_START}..{LAYER_END}",
                    },
                    sort_keys=True,
                )
            )
            return 2
        names.append(path.stem)
        vectors[path.stem] = mean_vector(loaded)

    matrix = [
        [round(cosine(vectors[left], vectors[right]), 4) for right in names]
        for left in names
    ]
    off_diagonal = [
        abs(matrix[i][j])
        for i in range(len(names))
        for j in range(len(names))
        if i != j
    ]
    payload = {
        "ok": True,
        "layers": [LAYER_START, LAYER_END],
        "cartridges": names,
        "cosine_matrix": matrix,
        "off_diagonal_max_abs": round(max(off_diagonal, default=0.0), 4),
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    width = max(len(name) for name in names) + 2
    print(" " * width + " ".join(f"{name[:12]:>12}" for name in names))
    for name, row in zip(names, matrix):
        print(f"{name:<{width}}" + " ".join(f"{value:>12.4f}" for value in row))
    print(json.dumps({"off_diagonal_max_abs": payload["off_diagonal_max_abs"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
