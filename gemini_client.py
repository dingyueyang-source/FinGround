"""Gemini adapter for the FinGround QA interface."""
import os
from time import perf_counter

from finground_qa.llm import LLMClient, LLMError, LLMResponse, normalize_usage
from finground_qa.pipeline import FinGroundQA

URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
MODEL = "gemini-3.5-flash-lite"


class GeminiClient(LLMClient):
    def __init__(self, key):
        self.api_key = key
        self.provider = "gemini"
        self.model = MODEL
        self.calls = 0
        self.timeout = 120

    def complete(self, system, user):
        start = perf_counter()
        payload = {"model": self.model, "response_format": {"type": "json_object"},
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": user}]}
        self.calls += 1
        data = self._post(URL, {"Authorization": f"Bearer {self.api_key}"}, payload)
        choices = data.get("choices") or []
        text = choices[0]["message"].get("content") if choices else None
        if not text or choices[0].get("finish_reason") != "stop":
            raise LLMError("Gemini request failed: incomplete response.")
        return LLMResponse(text, self.provider, self.model, usage=normalize_usage(data.get("usage")),
                           seconds=perf_counter() - start)


def make_qa(require_key=False):
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if require_key and not key:
        raise ValueError("Set GEMINI_API_KEY in the local environment or Colab Secrets.")
    return FinGroundQA(llm=GeminiClient(key)) if key else FinGroundQA()
