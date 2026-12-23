"""Tier 3 PyTorch adapter for ByteDance Ouro-1.4B / Ouro-2.6B looped LLMs.

Supports both single-axis RecurrentSteeringSchedule and per-actor
MultiAxisSteeringSchedule (Loops 1-2 diverge, Loops 3-4 unsteered cleanup)
and emits scalar-only LatentLoopTelemetry.
Requires: torch + transformers==4.54.1 (must be < 4.56.0).
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

from glyphlang import (
    ActorId,
    LatentLoopTelemetry,
    MultiAxisSteeringSchedule,
    RecurrentSteeringSchedule,
)

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:
    torch = None  # type: ignore[assignment]
    AutoModelForCausalLM = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]

SteeringScheduleLike = RecurrentSteeringSchedule | MultiAxisSteeringSchedule


def _schedule_axis_weights(schedule: SteeringScheduleLike) -> tuple[tuple[str, float], ...]:
    if isinstance(schedule, MultiAxisSteeringSchedule):
        return schedule.axis_weights
    return ((schedule.axis_name, 1.0),)


@dataclass(frozen=True, slots=True)
class OuroTurnOutput:
    text: str
    telemetry: LatentLoopTelemetry
    prompt_tokens: int
    completion_tokens: int


class _LoopHookState:
    def __init__(self, schedule: SteeringScheduleLike, total_ut_steps: int) -> None:
        self.schedule = schedule
        self.total_ut_steps = total_ut_steps
        self.current_ut: int = 0
        self.prev_norm_h: Any = None
        self._delta_sums: list[float] = [0.0] * max(total_ut_steps - 1, 1)
        self._delta_counts: list[int] = [0] * max(total_ut_steps - 1, 1)
        self._step_exit_probs: list[float] = []
        self._depth_sum: float = 0.0
        self._depth_count: int = 0

    def reset_forward_step(self) -> None:
        self._flush_step_depth()
        self.current_ut = 0
        self.prev_norm_h = None
        self._step_exit_probs.clear()

    def _flush_step_depth(self) -> None:
        if not self._step_exit_probs:
            return
        survival = 1.0
        expected_depth = 0.0
        n_steps = len(self._step_exit_probs)
        for idx, p_exit in enumerate(self._step_exit_probs):
            step_num = idx + 1
            if step_num == n_steps:
                expected_depth += step_num * survival
            else:
                expected_depth += step_num * (survival * p_exit)
                survival *= 1.0 - p_exit
        self._depth_sum += expected_depth
        self._depth_count += 1

    def finalize_telemetry(self, kv_tokens_used: int) -> LatentLoopTelemetry:
        self._flush_step_depth()
        mean_deltas = tuple(
            round(s / c, 6) if c > 0 else 0.0
            for s, c in zip(self._delta_sums, self._delta_counts)
        )
        mean_depth = (
            round(self._depth_sum / self._depth_count, 4)
            if self._depth_count > 0
            else float(self.total_ut_steps)
        )
        return LatentLoopTelemetry(
            mean_loop_deltas=mean_deltas,
            mean_effective_depth=mean_depth,
            kv_tokens_used=int(kv_tokens_used),
        )


class OuroPyTorchLoopPort:
    """Tier 3 ProposalPort backed by ByteDance/Ouro-1.4B or Ouro-2.6B."""

    def __init__(
        self,
        model_id: str = "ByteDance/Ouro-1.4B",
        *,
        device: str = "cuda",
        dtype_name: str = "float16",
        steering_bank: Mapping[str, Mapping[int, Any]] | None = None,
        cassette_path: Path | None = None,
    ) -> None:
        if torch is None or AutoModelForCausalLM is None:
            raise RuntimeError(
                "OuroPyTorchLoopPort requires torch and transformers==4.54.1 in your Tier 3 env"
            )
        self.model_id = model_id
        self.device = torch.device(device)
        self.dtype = getattr(torch, dtype_name)
        self.cassette_path = cassette_path

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
            device_map=None,
            trust_remote_code=True,
        ).to(self.device)
        self.model.eval()

        self.backbone = self.model.model
        self.num_layers = len(self.backbone.layers)
        self.hidden_size = int(self.model.config.hidden_size)
        self.total_ut_steps = int(getattr(self.model.config, "total_ut_steps", 4))

        self._steering_bank: dict[str, dict[int, Any]] = {}
        if steering_bank:
            for axis_name, layer_map in steering_bank.items():
                self.register_steering_axis(axis_name, layer_map)

    def register_steering_axis(self, axis_name: str, layer_vectors: Mapping[int, Any]) -> None:
        staged: dict[int, Any] = {}
        for layer_idx, vec in layer_vectors.items():
            if not (0 <= layer_idx < self.num_layers):
                raise ValueError(f"layer_idx {layer_idx} out of bounds")
            flat = vec.detach().reshape(-1)
            if flat.shape[0] != self.hidden_size:
                raise ValueError(f"vector dim {flat.shape[0]} != {self.hidden_size}")
            staged[layer_idx] = flat.to(device=self.device, dtype=self.dtype)
        self._steering_bank[axis_name] = staged

    @staticmethod
    def load_vectors_pt(path: str | Path) -> dict[int, Any]:
        if torch is None:
            raise RuntimeError("torch is required to load .pt steering vectors")
        raw = torch.load(path, map_location="cpu", weights_only=True)
        return {int(k): v for k, v in raw.items()}

    def _blend_layer_vector(
        self, layer_idx: int, axis_weights: tuple[tuple[str, float], ...]
    ) -> Any | None:
        blended = None
        for axis_name, weight in axis_weights:
            if weight == 0.0:
                continue
            axis_map = self._steering_bank.get(axis_name)
            if axis_map is None or layer_idx not in axis_map:
                continue
            term = weight * axis_map[layer_idx]
            blended = term if blended is None else (blended + term)
        return blended

    @contextmanager
    def _attach_loop_hooks(self, schedule: SteeringScheduleLike) -> Iterator[_LoopHookState]:
        axis_weights = _schedule_axis_weights(schedule)
        state = _LoopHookState(
            schedule=schedule,
            total_ut_steps=min(schedule.max_loops, self.total_ut_steps),
        )
        handles: list[Any] = []

        def _pre_backbone_hook(_module: Any, _inputs: Any) -> None:
            state.reset_forward_step()

        handles.append(self.backbone.register_forward_pre_hook(_pre_backbone_hook))

        lo = max(0, schedule.layer_start)
        hi = min(self.num_layers - 1, schedule.layer_end)
        for layer_idx in range(lo, hi + 1):
            blended_vec = self._blend_layer_vector(layer_idx, axis_weights)
            if blended_vec is None:
                continue

            def _make_layer_hook(layer_vec: Any):
                def _layer_hook(_module: Any, _inputs: Any, output: Any) -> Any:
                    ut = state.current_ut
                    if ut >= len(schedule.loop_alphas):
                        return output
                    alpha = schedule.loop_alphas[ut]
                    if alpha == 0.0:
                        return output
                    if isinstance(output, tuple):
                        hidden = output[0]
                        return (hidden + alpha * layer_vec.to(dtype=hidden.dtype), *output[1:])
                    return output + alpha * layer_vec.to(dtype=output.dtype)

                return _layer_hook

            handles.append(
                self.backbone.layers[layer_idx].register_forward_hook(_make_layer_hook(blended_vec))
            )

        def _norm_hook(_module: Any, _inputs: Any, output: Any) -> None:
            curr_h = output[:, -1, :].detach().to(torch.float32)
            ut = state.current_ut
            if state.prev_norm_h is not None and 0 < ut <= len(state._delta_sums):
                diff_norm = torch.linalg.vector_norm(curr_h - state.prev_norm_h, dim=-1)
                prev_norm = torch.linalg.vector_norm(state.prev_norm_h, dim=-1)
                rel_delta = (diff_norm / (prev_norm + 1e-9)).mean().item()
                state._delta_sums[ut - 1] += rel_delta
                state._delta_counts[ut - 1] += 1
            state.prev_norm_h = curr_h

        handles.append(self.backbone.norm.register_forward_hook(_norm_hook))

        def _exit_gate_hook(_module: Any, _inputs: Any, output: Any) -> Any:
            ut = state.current_ut
            p_exit = torch.sigmoid(output[:, -1, :].detach().to(torch.float32)).mean().item()
            state._step_exit_probs.append(p_exit)
            modified = output
            if (ut + 1) < schedule.min_loops:
                modified = torch.full_like(output, -1e4)
            state.current_ut += 1
            return modified

        handles.append(self.backbone.early_exit_gate.register_forward_hook(_exit_gate_hook))

        prev_ut_steps = getattr(self.backbone, "total_ut_steps", self.total_ut_steps)
        self.backbone.total_ut_steps = state.total_ut_steps
        try:
            yield state
        finally:
            self.backbone.total_ut_steps = prev_ut_steps
            for handle in handles:
                handle.remove()

    def generate_turn(
        self,
        prompt: str,
        schedule: SteeringScheduleLike,
        *,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ) -> OuroTurnOutput:
        with torch.inference_mode():
            encoded = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            prompt_tokens = int(encoded["input_ids"].shape[1])
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": temperature > 0.0,
                "pad_token_id": self.tokenizer.eos_token_id,
                "use_cache": True,
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = temperature
            with self._attach_loop_hooks(schedule) as hook_state:
                out_ids = self.model.generate(**encoded, **gen_kwargs)

        new_tokens = out_ids[0, prompt_tokens:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        telemetry = hook_state.finalize_telemetry(
            kv_tokens_used=prompt_tokens + int(new_tokens.shape[0])
        )
        result = OuroTurnOutput(
            text=text,
            telemetry=telemetry,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(new_tokens.shape[0]),
        )
        if self.cassette_path is not None:
            self.cassette_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cassette_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "model_id": self.model_id,
                            "prompt": prompt,
                            "axis_weights": [list(aw) for aw in _schedule_axis_weights(schedule)],
                            "loop_alphas": list(schedule.loop_alphas),
                            "output_text": result.text,
                            "mean_loop_deltas": list(telemetry.mean_loop_deltas),
                            "mean_effective_depth": telemetry.mean_effective_depth,
                            "kv_tokens_used": telemetry.kv_tokens_used,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
        return result

    def propose(
        self,
        *,
        actor_id: ActorId,
        context: Mapping[str, Any],
        schedule: SteeringScheduleLike,
    ) -> tuple[Mapping[str, Any], LatentLoopTelemetry | None]:
        out = self.generate_turn(
            str(context.get("prompt", "")),
            schedule,
            max_new_tokens=int(context.get("max_new_tokens", 384)),
            temperature=float(context.get("temperature", 0.0)),
        )
        try:
            parsed = json.loads(out.text.strip())
            if isinstance(parsed, dict):
                return parsed, out.telemetry
        except json.JSONDecodeError:
            pass
        return {"raw_text": out.text, "parse_error": True}, out.telemetry
