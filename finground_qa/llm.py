"""Thin LLM client for OpenAI or Anthropic, with an on-disk response cache.

Configuration (environment variables, never stored in the repository):
  OPENAI_API_KEY or ANTHROPIC_API_KEY   the key; the provider is picked from the key that is set
  FINGROUND_LLM_PROVIDER                optional: "openai" or "anthropic" to choose explicitly
  FINGROUND_LLM_MODEL                   optional model name (defaults: OpenAI gpt-4o-mini, Anthropic claude-haiku-5-5)
  FINGROUND_LLM_CACHE                   optional cache directory (default <FINGROUND_WORK_DIR>/llm_cache)

Responses are cached by a hash of (provider, model, prompts), so re-running an evaluation does
not pay for the same call twice, and results can be reproduced. OpenAI calls use temperature 0;
current Claude models do not accept a temperature, so Anthropic calls turn extended thinking off
instead (a short, direct reply) and rely on the cache for reproducibility.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

DEFAULT_MODELS = {"openai": "gpt-4o-mini", "anthropic": "claude-haiku-5-5"}
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    cached: bool = False
    usage: dict = field(default_factory=dict)
    seconds: float = 0.0


def normalize_usage(usage: dict) -> dict:
    """{"input_tokens", "output_tokens"} for both providers (OpenAI calls them prompt/completion)."""
    usage = usage or {}
    return {"input_tokens": int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0),
            "output_tokens": int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0)}


def parse_json(text: str) -> dict:
    """The JSON object in an LLM reply (tolerates ```json fences and text around the object)."""
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        start, end = s.find("{"), s.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(s[start:end + 1])
            except json.JSONDecodeError:
                pass
    raise LLMError("the LLM reply is not valid JSON")


class LLMClient:
    def __init__(self, provider: Optional[str] = None, model: Optional[str] = None,
                 api_key: Optional[str] = None, cache_dir: Optional[Path] = None,
                 timeout: float = 90.0, max_tokens: int = 1500,
                 mock: Optional[Callable[[str, str], str]] = None):
        """`mock(system, user) -> reply` replaces the API (tests and offline demos)."""
        self.mock = mock
        if mock is not None:
            self.provider, self.model, self.api_key = "mock", model or "mock", None
        else:
            self.provider = (provider or os.environ.get("FINGROUND_LLM_PROVIDER") or "").lower() or (
                "openai" if os.environ.get("OPENAI_API_KEY") else
                "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "")
            if self.provider not in ("openai", "anthropic"):
                raise LLMError("no LLM configured: set OPENAI_API_KEY or ANTHROPIC_API_KEY")
            key_var = "OPENAI_API_KEY" if self.provider == "openai" else "ANTHROPIC_API_KEY"
            self.api_key = api_key or os.environ.get(key_var)
            if not self.api_key:
                raise LLMError(f"{key_var} is not set")
            self.model = model or os.environ.get("FINGROUND_LLM_MODEL") or DEFAULT_MODELS.get(self.provider)
            if not self.model:
                raise LLMError("set FINGROUND_LLM_MODEL to the model name to use")
        self.timeout, self.max_tokens = timeout, max_tokens
        if cache_dir is None and os.environ.get("FINGROUND_LLM_CACHE"):
            cache_dir = Path(os.environ["FINGROUND_LLM_CACHE"])
        self.cache_dir = cache_dir
        self.calls = 0

    @staticmethod
    def available() -> bool:
        return bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"))

    def _cache_path(self, system: str, user: str) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        h = hashlib.sha256(json.dumps([self.provider, self.model, system, user]).encode()).hexdigest()
        return Path(self.cache_dir) / h[:2] / f"{h}.json"

    def complete(self, system: str, user: str) -> LLMResponse:
        path = self._cache_path(system, user)
        if path is not None and path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            return LLMResponse(d["text"], self.provider, self.model, True, d.get("usage", {}))
        t0 = time.perf_counter()
        if self.mock is not None:
            text, usage = self.mock(system, user), {}
        elif self.provider == "openai":
            text, usage = self._openai(system, user)
        else:
            text, usage = self._anthropic(system, user)
        self.calls += 1
        usage = normalize_usage(usage)
        resp = LLMResponse(text, self.provider, self.model, False, usage, time.perf_counter() - t0)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"text": text, "usage": usage, "model": self.model}), encoding="utf-8")
        return resp

    def complete_json(self, system: str, user: str) -> tuple[dict, LLMResponse]:
        resp = self.complete(system, user)
        return parse_json(resp.text), resp

    # ------------------------------------------------------------------ providers
    def _post(self, url: str, headers: dict, body: dict) -> dict:
        import requests
        last = None
        for attempt in range(4):
            try:
                r = requests.post(url, headers=headers, json=body, timeout=self.timeout)
            except requests.RequestException as e:
                last = f"network error: {e}"
            else:
                if r.status_code == 200:
                    return r.json()
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code not in (408, 409, 429, 500, 502, 503, 504, 529):
                    break
            if attempt < 3:
                time.sleep(2 ** attempt)
        raise LLMError(f"{self.provider} request failed ({last})")

    def _openai(self, system: str, user: str) -> tuple[str, dict]:
        body = {"model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            d = self._post(OPENAI_URL, headers, body)
        except LLMError as e:
            # newer reasoning models take max_completion_tokens and only the default temperature
            if "max_tokens" not in str(e) and "temperature" not in str(e):
                raise
            body.pop("temperature", None)
            body["max_completion_tokens"] = body.pop("max_tokens") * 4
            d = self._post(OPENAI_URL, headers, body)
        return d["choices"][0]["message"]["content"] or "", d.get("usage", {})

    def _anthropic(self, system: str, user: str) -> tuple[str, dict]:
        # No temperature: Claude 5.x models reject it (400). Thinking is turned off so the reply is the
        # JSON alone and stays within max_tokens; models that cannot turn it off get a larger budget.
        body = {"model": self.model, "max_tokens": self.max_tokens, "system": system,
                "thinking": {"type": "disabled"},
                "messages": [{"role": "user", "content": user}]}
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        try:
            d = self._post(ANTHROPIC_URL, headers, body)
        except LLMError as e:
            if "thinking" not in str(e):
                raise
            body.pop("thinking")
            body["max_tokens"] = self.max_tokens * 8
            d = self._post(ANTHROPIC_URL, headers, body)
        text = "".join(part.get("text", "") for part in d.get("content", []) if part.get("type") == "text")
        if d.get("stop_reason") == "max_tokens" and not text.strip():
            raise LLMError("the reply was cut off before any text (max_tokens too small)")
        return text, d.get("usage", {})
