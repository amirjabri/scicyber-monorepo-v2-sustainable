"""Tier 3 OpenAI-compatible adapter for Pixel 10 Pro Gemma 4 or local llama-server."""

from __future__ import annotations

import json
import re
import urllib.request
from typing import Any, Mapping

from glyphlang import ActorId, LatentLoopTelemetry, RecurrentSteeringSchedule

_THOUGHT_RE = re.compile(r"<\|thought\|>.*?<\|/thought\|>|<think>.*?</think>", re.DOTALL)


def strip_gemma_thoughts(text: str) -> str:
    """Strip hidden reasoning tags before feeding turns back into compact mobile KV cache."""
    return _THOUGHT_RE.sub("", text).strip()


class OpenAICompatProposalPort:
    """Connects to Pixel 10 Pro Gemma 4 (adb forward tcp:8080 tcp:8080) or Qwen4 llama-server."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8080/v1",
        model: str = "gemma4",
        api_key: str = "local-none",
        timeout_s: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s

    def propose(
        self,
        *,
        actor_id: ActorId,
        context: Mapping[str, Any],
        schedule: RecurrentSteeringSchedule,
    ) -> tuple[Mapping[str, Any], LatentLoopTelemetry | None]:
        prompt = str(context.get("prompt", ""))
        body = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "Respond ONLY with a single valid JSON object."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": float(context.get("temperature", 0.2)),
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))

        content = raw["choices"][0]["message"]["content"]
        cleaned = strip_gemma_thoughts(content)
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed, None
        except json.JSONDecodeError:
            pass
        return {"raw_text": cleaned, "parse_error": True}, None
