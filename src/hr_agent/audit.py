"""Append-only JSONL audit trail: one line per agent step, per request."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class AuditLog:
    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, thread_id: str, step: str, **data: Any) -> None:
        event = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "thread_id": thread_id,
            "step": step,
            **data,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")

    def events(self, thread_id: str | None = None) -> list[dict]:
        if not self.path.exists():
            return []
        rows = [json.loads(line) for line in self.path.read_text("utf-8").splitlines() if line.strip()]
        return [r for r in rows if thread_id is None or r["thread_id"] == thread_id]
