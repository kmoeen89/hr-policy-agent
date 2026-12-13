"""Runtime settings from environment variables (or a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    embed_model: str
    audit_log: str
    min_confidence: float


def get_settings() -> Settings:
    load_dotenv()
    return Settings(
        llm_base_url=os.getenv("LLM_BASE_URL", "http://localhost:8000/v1"),
        llm_api_key=os.getenv("LLM_API_KEY", "not-needed-for-local-vllm"),
        llm_model=os.getenv("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
        # Multilingual model so an Arabic question can retrieve an English policy and vice versa.
        embed_model=os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
        audit_log=os.getenv("AUDIT_LOG", "audit/audit.jsonl"),
        # Below this classifier confidence the agent hands off to a human.
        min_confidence=float(os.getenv("MIN_CONFIDENCE", "0.6")),
    )
