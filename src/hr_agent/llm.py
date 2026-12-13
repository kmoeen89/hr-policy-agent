"""Thin wrapper over any OpenAI-compatible chat endpoint (vLLM, Ollama, hosted APIs)."""

from __future__ import annotations

import json
import os
import re

from .config import Settings


def _client_class():
    # With Langfuse keys set, use its drop-in OpenAI client so every call is traced.
    if os.getenv("LANGFUSE_PUBLIC_KEY"):
        try:
            from langfuse.openai import OpenAI  # type: ignore

            return OpenAI
        except ImportError:
            pass
    from openai import OpenAI

    return OpenAI


def parse_json(text: str) -> dict:
    """Extract the first JSON object from a model reply. Returns {} if there is none."""
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


class LLM:
    def __init__(self, settings: Settings) -> None:
        self.client = _client_class()(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
        self.model = settings.llm_model

    def chat(self, system: str, user: str, temperature: float = 0.0, max_tokens: int = 500) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return (response.choices[0].message.content or "").strip()
