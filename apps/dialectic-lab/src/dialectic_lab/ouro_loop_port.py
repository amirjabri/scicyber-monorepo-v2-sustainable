"""Tier 3 PyTorch adapter for ByteDance Ouro-1.4B / Ouro-2.6B looped LLMs.

Supports both single-axis RecurrentSteeringSchedule and per-actor
MultiAxisSteeringSchedule (Loops 1-2 diverge, Loops 3-4 unsteered cleanup)
and emits scalar-only LatentLoopTelemetry.
Requires: torch + transformers==4.54.1 (must be < 4.56.0).
"""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

from dialectic_lab.cassette import JsonlCassettePort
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

# --- Ouro-Thinking harness defaults (AGENTS.md Phase 3 / gfx900) -----------
DEFAULT_TOTAL_UT_STEPS = 4
DEFAULT_EARLY_EXIT_THRESHOLD = 1.0
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.7
DEFAULT_MAX_NEW_TOKENS = 512
DEFAULT_USE_CACHE = False

#: Explicit `` reasoning`` trace split before JSON / GL-HONEST-06 parsing.
_THINK_RE = re.compile(r"\u003cthink\u003e(.*?)\u003c/think\u003e", re.DOTALL)


def split_think_and_answer(text: str) -> tuple[str, str]:
    """Split an Ouro-Thinking trace from its final payload.

    Returns ``(thinking_trace, answer_payload)``; the raw thinking trace is
    archived in cassette metadata and never fed to the JSON / GL-HONEST-06
    parser.
    """
    raw = str(text)
    blocks = _THINK_RE.findall(raw)
    thinking = "\n".join(block.strip() for block in blocks if block.strip()).strip()
    answer = _THINK_RE.sub("", raw).strip()
    return thinking, answer


def _resolve_dtype(dtype_name: str) -> Any:
    """Resolve the model dtype; bfloat16 / 'auto' are forbidden on gfx900."""
    if torch is None:
        raise RuntimeError("torch is required to resolve a model dtype")
    name = str(dtype_name or "float16").strip().lower()
    if name in ("bfloat16", "bf16", "auto"):
        name = "float16"
    dtype = getattr(torch, name, None)
    if dtype is None:
        raise ValueError(f"unsupported dtype_name: {dtype_name!r}")
    return dtype


def _keep_rope_fp32(model: Any) -> int:
    """Cast rotary RoPE buffers/params back to FP32 (gfx900 fp16 overflow guard)."""
    if torch is None:
        return 0
    touched = 0
    for name, param in model.named_parameters():
        if ("rotary" in name or "inv_freq" in name) and param.is_floating_point():
            param.data = param.data.to(torch.float32)
            touched += 1
    for name, buf in model.named_buffers():
        if ("rotary" in name or "inv_freq" in name) and buf.is_floating_point():
            buf.data = buf.data.to(torch.float32)
            touched += 1
    return touched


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
    thinking: str = ""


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
        model_id: str = "ByteDance/Ouro-1.4B-Thinking",
        *,
        device: str = "cuda",
        dtype_name: str = "float16",
        early_exit_threshold: float = DEFAULT_EARLY_EXIT_THRESHOLD,
        steering_bank: Mapping[str, Mapping[int, Any]] | None = None,
        cassette_path: Path | None = None,
    ) -> None:
        if torch is None or AutoModelForCausalLM is None:
            raise RuntimeError(
                "OuroPyTorchLoopPort requires torch and transformers==4.54.1 in your Tier 3 env"
            )
        self.model_id = model_id
        self.device = torch.device(device)
        self.dtype = _resolve_dtype(dtype_name)
        self.cassette_path = cassette_path
        self.early_exit_threshold = float(early_exit_threshold)

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
            device_map=None,
            trust_remote_code=True,
        ).to(self.device)
        self.model.eval()
        # gfx900: fp16 rotary buffers overflow; keep RoPE maths in FP32.
        self.rope_buffers_fp32 = _keep_rope_fp32(self.model)
        if hasattr(self.model.config, "early_exit_threshold"):
            self.model.config.early_exit_threshold = self.early_exit_threshold

        self.backbone = self.model.model
        self.num_layers = len(self.backbone.layers)
        self.hidden_size = int(self.model.config.hidden_size)
        self.total_ut_steps = int(
            getattr(self.model.config, "total_ut_steps", DEFAULT_TOTAL_UT_STEPS)
        )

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

    def _encode_prompt(self, prompt: str) -> Any:
        """Tokenize with the model chat template (``add_generation_prompt``) when present."""
        tokenizer = self.tokenizer
        chat_template = getattr(tokenizer, "chat_template", None)
        if chat_template:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(rendered, str) and rendered:
                return tokenizer(rendered, return_tensors="pt").to(self.device)
        return tokenizer(prompt, return_tensors="pt").to(self.device)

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
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        use_cache: bool = DEFAULT_USE_CACHE,
    ) -> OuroTurnOutput:
        with torch.inference_mode():
            encoded = self._encode_prompt(prompt)
            prompt_tokens = int(encoded["input_ids"].shape[1])
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": int(max_new_tokens),
                "do_sample": temperature > 0.0,
                "pad_token_id": self.tokenizer.eos_token_id,
                "use_cache": bool(use_cache),
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)
            with self._attach_loop_hooks(schedule) as hook_state:
                out_ids = self.model.generate(**encoded, **gen_kwargs)

        new_tokens = out_ids[0, prompt_tokens:]
        raw_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        thinking, answer = split_think_and_answer(raw_text)
        telemetry = hook_state.finalize_telemetry(
            kv_tokens_used=prompt_tokens + int(new_tokens.shape[0])
        )
        result = OuroTurnOutput(
            text=answer,
            telemetry=telemetry,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(new_tokens.shape[0]),
            thinking=thinking,
        )
        if self.cassette_path is not None:
            JsonlCassettePort(self.cassette_path).record(
                {
                    "model_id": self.model_id,
                    "prompt": prompt,
                    "axis_weights": [list(aw) for aw in _schedule_axis_weights(schedule)],
                    "loop_alphas": list(schedule.loop_alphas),
                    "output_text": raw_text,
                    "answer_text": answer,
                    "metadata": {
                        "thinking_trace": thinking,
                        "thinking_chars": len(thinking),
                        "answer_chars": len(answer),
                        "use_cache": bool(use_cache),
                        "temperature": float(temperature),
                        "top_p": float(top_p),
                        "early_exit_threshold": self.early_exit_threshold,
                    },
                    "mean_loop_deltas": list(telemetry.mean_loop_deltas),
                    "mean_effective_depth": telemetry.mean_effective_depth,
                    "kv_tokens_used": telemetry.kv_tokens_used,
                }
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
            max_new_tokens=int(context.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS)),
            temperature=float(context.get("temperature", DEFAULT_TEMPERATURE)),
            top_p=float(context.get("top_p", DEFAULT_TOP_P)),
        )
        try:
            parsed = json.loads(out.text.strip())
            if isinstance(parsed, dict):
                return parsed, out.telemetry
        except json.JSONDecodeError:
            pass
        return {"raw_text": out.text, "parse_error": True}, out.telemetry
