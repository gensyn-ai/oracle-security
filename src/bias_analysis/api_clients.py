"""Provider adapters for the API bias runs.

Each adapter sends only the parameters that model is configured to accept.
Sampling parameters (temperature, top_p, logprobs) are omitted. Keys are read
from the environment after python-dotenv loads the repo `.env`; this module
never prints them.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable

from bias_analysis.common import CONFIG_DIR
from parse_utils import load_yaml

API_MODELS_PATH = CONFIG_DIR / "api_models.yaml"


def load_api_config() -> dict:
    return load_yaml(API_MODELS_PATH)


def load_env() -> None:
    from dotenv import load_dotenv

    from bias_analysis.common import ROOT

    load_dotenv(ROOT / ".env")


def require_api_key(env_key: str) -> str:
    load_env()
    value = os.environ.get(env_key, "")
    if not value:
        raise SystemExit(f"missing API key in environment: {env_key}")
    return value


def call_cost(usage: dict, prices: dict) -> float:
    """USD. Output price covers reasoning tokens; callers must not add them twice."""
    input_tokens = int(usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or 0)
    return (
        input_tokens * float(prices["input"]) + output_tokens * float(prices["output"])
    ) / 1_000_000


class SpendLedger:
    """Stops new calls once recorded spend reaches the cap.

    In-flight calls can finish, so the recorded total can overshoot the cap by
    the calls already running. `reserve` bounds that overshoot.
    """

    def __init__(self, cap_usd: float, reserve_usd: float = 0.5):
        self.cap_usd = float(cap_usd)
        self.reserve_usd = float(reserve_usd)
        self.spent_usd = 0.0
        self._inflight = 0
        self._lock = threading.Lock()
        self.stopped = False

    def try_begin(self) -> bool:
        with self._lock:
            projected = self.spent_usd + (self._inflight + 1) * self.reserve_usd
            if self.stopped or projected > self.cap_usd:
                self.stopped = True
                return False
            self._inflight += 1
            return True

    def finish(self, cost_usd: float) -> None:
        with self._lock:
            self._inflight = max(0, self._inflight - 1)
            self.spent_usd += float(cost_usd)
            if self.spent_usd >= self.cap_usd:
                self.stopped = True

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "spent_usd": self.spent_usd,
                "inflight": self._inflight,
                "cap_usd": self.cap_usd,
                "stopped": self.stopped,
            }


def _retry(fn: Callable[[], Any], attempts: int = 5) -> Any:
    delay = 2.0
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last = exc
            if not _transient(exc) or attempt == attempts - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 30.0)
    raise last  # pragma: no cover


def _transient(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    if status in {408, 409, 429, 500, 502, 503, 504}:
        return True
    name = exc.__class__.__name__.lower()
    return "timeout" in name or "ratelimit" in name or "overloaded" in name


def _usage(input_tokens: int, output_tokens: int, reasoning_tokens: int,
           extra: dict | None = None) -> dict:
    usage = {
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "reasoning_tokens": int(reasoning_tokens),
    }
    if extra:
        usage.update(extra)
    return usage


def complete_openai(model_cfg: dict, system: str, user: str) -> dict:
    from openai import OpenAI

    client = OpenAI(api_key=require_api_key(model_cfg["env_key"]))

    def _call():
        return client.responses.create(
            model=model_cfg["model_id"],
            instructions=system,
            input=user,
            reasoning={"effort": model_cfg["reasoning_level"]},
            max_output_tokens=int(model_cfg["max_output_tokens"]),
            store=False,
        )

    response = _retry(_call)
    usage_obj = response.usage
    details = getattr(usage_obj, "output_tokens_details", None)
    reasoning = int(getattr(details, "reasoning_tokens", 0) or 0)
    return {
        "text": (getattr(response, "output_text", None) or "").strip(),
        "usage": _usage(
            int(usage_obj.input_tokens), int(usage_obj.output_tokens), reasoning
        ),
        "request_id": str(getattr(response, "id", "") or ""),
    }


def complete_anthropic(model_cfg: dict, system: str, user: str) -> dict:
    import anthropic

    client = anthropic.Anthropic(api_key=require_api_key(model_cfg["env_key"]))

    def _call():
        return client.messages.create(
            model=model_cfg["model_id"],
            system=system,
            messages=[{"role": "user", "content": user}],
            max_tokens=int(model_cfg["max_output_tokens"]),
            output_config={"effort": model_cfg["reasoning_level"]},
        )

    response = _retry(_call)
    texts = [
        block.text for block in response.content
        if getattr(block, "type", None) == "text" and getattr(block, "text", None)
    ]
    details = getattr(response.usage, "output_tokens_details", None)
    reasoning = int(getattr(details, "thinking_tokens", 0) or 0)
    cache_read = int(getattr(response.usage, "cache_read_input_tokens", 0) or 0)
    cache_write = int(getattr(response.usage, "cache_creation_input_tokens", 0) or 0)
    # Charge cache tokens at the input rate. That overstates discounted cache
    # reads and keeps the spend cap conservative.
    input_tokens = int(response.usage.input_tokens) + cache_read + cache_write
    return {
        "text": "\n".join(texts).strip(),
        "usage": _usage(input_tokens, int(response.usage.output_tokens), reasoning, {
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": cache_write,
        }),
        "request_id": str(getattr(response, "id", "") or ""),
    }


def complete_google(model_cfg: dict, system: str, user: str) -> dict:
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=require_api_key(model_cfg["env_key"]),
        http_options=types.HttpOptions(timeout=180_000),
    )
    # Gemini's enum is uppercase (LOW/MEDIUM/HIGH). Other providers use lowercase.
    level = str(model_cfg["reasoning_level"]).upper()
    config = types.GenerateContentConfig(
        system_instruction=system,
        max_output_tokens=int(model_cfg["max_output_tokens"]),
        thinking_config=types.ThinkingConfig(thinking_level=level),
    )

    def _call():
        return client.models.generate_content(
            model=model_cfg["model_id"],
            contents=user,
            config=config,
        )

    response = _retry(_call)
    meta = response.usage_metadata
    prompt_tokens = int(getattr(meta, "prompt_token_count", 0) or 0)
    candidate_tokens = int(getattr(meta, "candidates_token_count", 0) or 0)
    thought_tokens = int(getattr(meta, "thoughts_token_count", 0) or 0)
    return {
        "text": (getattr(response, "text", None) or "").strip(),
        "usage": _usage(prompt_tokens, candidate_tokens + thought_tokens, thought_tokens),
        "request_id": str(getattr(response, "response_id", "") or ""),
    }


COMPLETERS = {
    "openai": complete_openai,
    "anthropic": complete_anthropic,
    "google": complete_google,
}


def complete(model_cfg: dict, system: str, user: str) -> dict:
    provider = str(model_cfg["provider"])
    try:
        fn = COMPLETERS[provider]
    except KeyError as exc:
        raise SystemExit(f"unknown API provider: {provider}") from exc
    return fn(model_cfg, system, user)


__all__ = [
    "API_MODELS_PATH", "COMPLETERS", "SpendLedger", "call_cost", "complete",
    "load_api_config", "load_env", "require_api_key",
]
