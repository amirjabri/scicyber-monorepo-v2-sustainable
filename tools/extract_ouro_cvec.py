#!/usr/bin/env python3
"""Extract mean-difference per-layer steering vectors for ByteDance/Ouro-1.4B or 2.6B."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.inference_mode()
def collect_mean_activations(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    lines: list[str],
    device: torch.device,
) -> dict[int, torch.Tensor]:
    backbone = model.model
    num_layers = len(backbone.layers)
    sums: dict[int, torch.Tensor] = {}
    counts: dict[int, int] = {i: 0 for i in range(num_layers)}
    current_ut = {"step": 0}
    handles = []

    def _pre_hook(_mod, _inp):
        current_ut["step"] = 0

    handles.append(backbone.register_forward_pre_hook(_pre_hook))

    def _exit_hook(_mod, _inp, out):
        current_ut["step"] += 1
        return out

    handles.append(backbone.early_exit_gate.register_forward_hook(_exit_hook))

    for idx in range(num_layers):
        def _make_hook(layer_idx: int):
            def _hook(_mod, _inp, out):
                if current_ut["step"] > 1:
                    return
                hidden = out[0] if isinstance(out, tuple) else out
                vec = hidden[:, -1, :].detach().to(torch.float32).mean(dim=0).cpu()
                sums[layer_idx] = vec if layer_idx not in sums else (sums[layer_idx] + vec)
                counts[layer_idx] += 1
            return _hook
        handles.append(backbone.layers[idx].register_forward_hook(_make_hook(idx)))

    try:
        for line in lines:
            text = line.replace("\\n", "\n")
            enc = tokenizer(text, return_tensors="pt").to(device)
            model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    return {i: sums[i] / max(counts[i], 1) for i in sums}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="ByteDance/Ouro-1.4B")
    parser.add_argument("--pairs-dir", type=Path, default=Path("sweeps/cvec_analogical"))
    parser.add_argument("--out", type=Path, default=Path("sweeps/ouro_analogical.pt"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    pos_lines = [ln for ln in (args.pairs_dir / "positive.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    neg_lines = [ln for ln in (args.pairs_dir / "negative.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    pos_means = collect_mean_activations(model, tokenizer, pos_lines, device)
    neg_means = collect_mean_activations(model, tokenizer, neg_lines, device)

    vectors = {}
    for layer_idx in sorted(pos_means.keys()):
        diff = pos_means[layer_idx] - neg_means[layer_idx]
        norm = torch.linalg.vector_norm(diff).clamp_min(1e-8)
        vectors[layer_idx] = diff / norm

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(vectors, args.out)
    print(f"Saved {len(vectors)} normalized per-layer Ouro steering vectors to {args.out}")


if __name__ == "__main__":
    main()
