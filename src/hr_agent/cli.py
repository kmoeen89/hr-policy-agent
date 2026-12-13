"""Interactive demo: chat as an employee; approve or reject leave as the HR approver.

    hr-agent chat --employee E001
"""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path

from langgraph.types import Command

from .audit import AuditLog
from .config import get_settings
from .graph import build_graph
from .knowledge import PolicyKnowledge
from .llm import LLM
from .tools import EmployeeDirectory

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(prog="hr-agent")
    sub = parser.add_subparsers(dest="command", required=True)
    chat_p = sub.add_parser("chat")
    chat_p.add_argument("--employee", default="E001")
    chat_p.add_argument("--data", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    settings = get_settings()
    print("Loading policies and embedding model...")
    graph = build_graph(
        llm=LLM(settings),
        knowledge=PolicyKnowledge(args.data / "policies", settings.embed_model),
        directory=EmployeeDirectory.from_json(args.data / "employees.json"),
        audit=AuditLog(settings.audit_log),
        min_confidence=settings.min_confidence,
    )
    print(f"Chatting as {args.employee}. Arabic or English. Ctrl+C to quit.\n")

    while True:
        try:
            message = input("employee> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not message:
            continue
        thread_id = uuid.uuid4().hex[:12]
        config = {"configurable": {"thread_id": thread_id}}
        result = graph.invoke(
            {"thread_id": thread_id, "employee_id": args.employee, "message": message}, config=config
        )
        while "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            print(f"\n[HR approval queue] {payload['request']}")
            approved = input("hr-approver> approve? (y/n) ").strip().lower().startswith("y")
            note = "" if approved else input("hr-approver> note for employee: ").strip()
            result = graph.invoke(
                Command(resume={"approved": approved, "approver": "hr-demo", "note": note}), config=config
            )
        print(f"agent> {result['response']}\n")


if __name__ == "__main__":
    main()
