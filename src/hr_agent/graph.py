"""The HR agent as a LangGraph state machine.

guard ──sensitive──────────────────────────────────────────► escalate
  │
classify ──low confidence / other─────────────────────────► escalate
  ├─ policy_question ─► answer_policy ──no evidence───────► escalate
  ├─ leave_balance ───► balance            (no LLM: a lookup)
  └─ leave_request ───► prepare_request ──insufficient────► END
                              └──► hr_approval (interrupt: a person decides) ─► END

Every node writes to the audit log. The model classifies and phrases answers.
It never approves anything, and never sees topics the guardrails route to a person.
"""

from __future__ import annotations

import uuid
from typing import Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .audit import AuditLog
from .guardrails import detect_language, sensitive_topic
from .llm import parse_json
from .tools import EmployeeDirectory

INTENTS = {"policy_question", "leave_balance", "leave_request", "other"}
INSUFFICIENT = "INSUFFICIENT_EVIDENCE"

CLASSIFY_PROMPT = """Classify an employee's HR message. Reply with JSON only:
{"intent": "policy_question" | "leave_balance" | "leave_request" | "other",
 "confidence": number between 0 and 1,
 "leave_type": "annual" | "sick" | null,
 "days": integer or null,
 "start_date": "YYYY-MM-DD" or null,
 "search_query_en": the message rewritten as a short English search query}
The message may be in Arabic or English."""

ANSWER_PROMPT = f"""You answer employee questions about company HR policy.
Use ONLY the numbered policy excerpts. Cite each fact like [1].
Answer in the same language as the question ({{language}}).
If the excerpts do not answer the question, reply with exactly: {INSUFFICIENT}
Keep it under 4 sentences."""

MESSAGES = {
    "balance": {
        "en": "Your current balance is {annual} days of annual leave and {sick} days of sick leave.",
        "ar": "رصيدك الحالي {annual} يومًا من الإجازة السنوية و{sick} يومًا من الإجازة المرضية.",
    },
    "insufficient": {
        "en": "You don't have enough {leave_type} leave for this request: you asked for {days} days and have {available}.",
        "ar": "رصيدك لا يكفي لهذا الطلب: طلبت {days} يومًا والمتاح لديك {available} يومًا.",
    },
    "incomplete": {
        "en": "To request leave, please tell me the number of days and the start date.",
        "ar": "لتقديم طلب إجازة، يرجى ذكر عدد الأيام وتاريخ البداية.",
    },
    "approved": {
        "en": "HR approved your {leave_type} leave: {days} days from {start_date}. Remaining balance: {remaining} days.",
        "ar": "وافقت الموارد البشرية على إجازتك: {days} يومًا تبدأ في {start_date}. الرصيد المتبقي: {remaining} يومًا.",
    },
    "rejected": {
        "en": "HR did not approve your leave request. Note from HR: {note}",
        "ar": "لم توافق الموارد البشرية على طلب إجازتك. ملاحظة الموارد البشرية: {note}",
    },
    "escalated": {
        "en": "I've passed this to the HR team (ticket {ticket}). A specialist will contact you directly.",
        "ar": "تمت إحالة طلبك إلى فريق الموارد البشرية (رقم التذكرة {ticket}). سيتواصل معك أحد المختصين مباشرة.",
    },
    "unknown_employee": {
        "en": "I couldn't find your employee record. I've passed this to HR (ticket {ticket}).",
        "ar": "لم أجد سجلك الوظيفي. تمت إحالة طلبك إلى الموارد البشرية (رقم التذكرة {ticket}).",
    },
}


def merge_hits(result_lists: list[list[tuple[Any, float]]], k: int) -> list[tuple[Any, float]]:
    """Merge several searches, keeping each chunk once at its best score."""
    best: dict[tuple[str, str], tuple[Any, float]] = {}
    for results in result_lists:
        for chunk, score in results:
            key = (chunk.source, chunk.section)
            if key not in best or score > best[key][1]:
                best[key] = (chunk, score)
    return sorted(best.values(), key=lambda pair: pair[1], reverse=True)[:k]


def say(key: str, language: str, **values: Any) -> str:
    return MESSAGES[key][language].format(**values)


class HRState(TypedDict, total=False):
    thread_id: str
    employee_id: str
    message: str
    language: str
    intent: str
    confidence: float
    leave_type: str
    days: int | None
    start_date: str | None
    search_query_en: str | None
    request: dict
    response: str
    escalated: bool
    escalation_reason: str
    ticket: str


def build_graph(llm: Any, knowledge: Any, directory: EmployeeDirectory, audit: AuditLog, min_confidence: float = 0.6):
    def guard(state: HRState) -> HRState:
        language = detect_language(state["message"])
        topic = sensitive_topic(state["message"])
        audit.record(state["thread_id"], "guard", employee_id=state["employee_id"], language=language, sensitive=topic)
        update: HRState = {"language": language}
        if topic:
            update.update(escalated=True, escalation_reason=f"sensitive:{topic}")
        elif directory.get(state["employee_id"]) is None:
            update.update(escalated=True, escalation_reason="unknown_employee")
        return update

    def after_guard(state: HRState) -> str:
        return "escalate" if state.get("escalated") else "classify"

    def classify(state: HRState) -> HRState:
        result = parse_json(llm.chat(CLASSIFY_PROMPT, state["message"]))
        intent = result.get("intent") if result.get("intent") in INTENTS else "other"
        try:
            confidence = float(result.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        days = result.get("days")
        update: HRState = {
            "intent": intent,
            "confidence": confidence,
            "leave_type": "sick" if result.get("leave_type") == "sick" else "annual",
            "days": days if isinstance(days, int) else None,
            "start_date": result.get("start_date"),
            "search_query_en": result.get("search_query_en") if isinstance(result.get("search_query_en"), str) else None,
        }
        audit.record(state["thread_id"], "classify", **update)
        if intent == "other" or confidence < min_confidence:
            update.update(escalated=True, escalation_reason=f"low_confidence:{intent}:{confidence:.2f}")
        return update

    def after_classify(state: HRState) -> str:
        if state.get("escalated"):
            return "escalate"
        return {"policy_question": "answer_policy", "leave_balance": "balance", "leave_request": "prepare_request"}[
            state["intent"]
        ]

    def answer_policy(state: HRState) -> HRState:
        # Search with the original message AND an English rewrite. Multilingual embeddings
        # alone missed English-only policies for Arabic questions in testing.
        hits = merge_hits(
            [knowledge.search(q, k=4) for q in {state["message"], state.get("search_query_en") or state["message"]}],
            k=4,
        )
        excerpts = "\n\n".join(f"[{i}] ({c.source}; {c.section})\n{c.text}" for i, (c, _) in enumerate(hits, 1))
        language = "Arabic" if state["language"] == "ar" else "English"
        reply = llm.chat(ANSWER_PROMPT.format(language=language), f"Excerpts:\n{excerpts}\n\nQuestion: {state['message']}")
        sources = [f"{c.source}#{c.section}" for c, _ in hits]
        if INSUFFICIENT in reply or "[" not in reply:
            audit.record(state["thread_id"], "answer_policy", outcome="no_evidence", sources=sources)
            return {"escalated": True, "escalation_reason": "policy_not_found"}
        audit.record(state["thread_id"], "answer_policy", outcome="answered", sources=sources)
        return {"response": reply}

    def after_policy(state: HRState) -> str:
        return "escalate" if state.get("escalated") else END

    def balance(state: HRState) -> HRState:
        emp = directory.get(state["employee_id"])
        audit.record(state["thread_id"], "balance", annual=emp.annual_leave_balance, sick=emp.sick_leave_balance)
        return {"response": say("balance", state["language"], annual=emp.annual_leave_balance, sick=emp.sick_leave_balance)}

    def prepare_request(state: HRState) -> HRState:
        lang, days, leave_type = state["language"], state.get("days"), state.get("leave_type", "annual")
        if not days or days <= 0 or not state.get("start_date"):
            audit.record(state["thread_id"], "prepare_request", outcome="incomplete")
            return {"response": say("incomplete", lang)}
        available = directory.balance(state["employee_id"], leave_type)
        if days > available:
            audit.record(state["thread_id"], "prepare_request", outcome="insufficient", days=days, available=available)
            return {"response": say("insufficient", lang, leave_type=leave_type, days=days, available=available)}
        request = {
            "employee_id": state["employee_id"],
            "leave_type": leave_type,
            "days": days,
            "start_date": state["start_date"],
            "balance_before": available,
        }
        audit.record(state["thread_id"], "prepare_request", outcome="awaiting_approval", request=request)
        return {"request": request}

    def after_prepare(state: HRState) -> str:
        return "hr_approval" if state.get("request") else END

    def hr_approval(state: HRState) -> HRState:
        # Execution pauses here until a person resumes the thread with a decision.
        decision = interrupt({"type": "leave_approval", "thread_id": state["thread_id"], "request": state["request"]})
        req, lang = state["request"], state["language"]
        approved = bool(decision.get("approved"))
        audit.record(
            state["thread_id"], "hr_approval", approved=approved, approver=decision.get("approver"), note=decision.get("note")
        )
        if not approved:
            return {"response": say("rejected", lang, note=decision.get("note") or "-")}
        remaining = directory.deduct(req["employee_id"], req["leave_type"], req["days"])
        return {"response": say("approved", lang, remaining=remaining, **{k: req[k] for k in ("leave_type", "days", "start_date")})}

    def escalate(state: HRState) -> HRState:
        ticket = f"HR-{uuid.uuid4().hex[:6].upper()}"
        audit.record(state["thread_id"], "escalate", reason=state.get("escalation_reason"), ticket=ticket)
        key = "unknown_employee" if state.get("escalation_reason") == "unknown_employee" else "escalated"
        return {"ticket": ticket, "response": say(key, state.get("language", "en"), ticket=ticket)}

    graph = StateGraph(HRState)
    for name, fn in [
        ("guard", guard),
        ("classify", classify),
        ("answer_policy", answer_policy),
        ("balance", balance),
        ("prepare_request", prepare_request),
        ("hr_approval", hr_approval),
        ("escalate", escalate),
    ]:
        graph.add_node(name, fn)
    graph.add_edge(START, "guard")
    graph.add_conditional_edges("guard", after_guard, ["escalate", "classify"])
    graph.add_conditional_edges("classify", after_classify, ["escalate", "answer_policy", "balance", "prepare_request"])
    graph.add_conditional_edges("answer_policy", after_policy, ["escalate", END])
    graph.add_conditional_edges("prepare_request", after_prepare, ["hr_approval", END])
    graph.add_edge("balance", END)
    graph.add_edge("hr_approval", END)
    graph.add_edge("escalate", END)
    # The checkpointer is what lets a paused approval resume later. Use a database-backed
    # saver (e.g. langgraph-checkpoint-postgres) in production.
    return graph.compile(checkpointer=InMemorySaver())
