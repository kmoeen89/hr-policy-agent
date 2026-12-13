"""Agent tests with a fake LLM and fake knowledge base: no network, no model downloads."""

import json

import pytest
from langgraph.types import Command

from hr_agent.audit import AuditLog
from hr_agent.graph import build_graph, merge_hits
from hr_agent.guardrails import detect_language, sensitive_topic
from hr_agent.knowledge import PolicyChunk, split_policy
from hr_agent.llm import parse_json
from hr_agent.tools import Employee, EmployeeDirectory


class FakeLLM:
    def __init__(self, classification: dict, answer: str = "Employees get 21 days [1]."):
        self.classification = classification
        self.answer = answer
        self.calls = 0

    def chat(self, system, user, **_):
        self.calls += 1
        return json.dumps(self.classification) if "Classify" in system else self.answer


class FakeKnowledge:
    def search(self, query, k=4):
        return [(PolicyChunk("leave_policy_en.md", "Leave > Annual Leave", "21 days per year"), 0.8)]


@pytest.fixture
def setup(tmp_path):
    directory = EmployeeDirectory({"E001": Employee("E001", "Test", "M1", 10, 30)})
    audit = AuditLog(str(tmp_path / "audit.jsonl"))
    return directory, audit


def run(llm, directory, audit, message, employee="E001", thread="t1"):
    graph = build_graph(llm, FakeKnowledge(), directory, audit)
    config = {"configurable": {"thread_id": thread}}
    return graph, config, graph.invoke({"thread_id": thread, "employee_id": employee, "message": message}, config)


def test_language_detection():
    assert detect_language("How many leave days do I have?") == "en"
    assert detect_language("كم رصيد إجازتي؟") == "ar"


@pytest.mark.parametrize(
    "text, category",
    [
        ("I want to report harassment by my manager", "harassment_or_discrimination"),
        ("هل يمكن فصل موظف أثناء الإجازة؟", "termination"),
        ("Can I get a salary increase this year?", "pay_change"),
        ("How many annual leave days do I get?", None),
    ],
)
def test_sensitive_topics(text, category):
    assert sensitive_topic(text) == category


def test_parse_json_tolerates_extra_text():
    assert parse_json('Sure! {"intent": "leave_balance", "confidence": 0.9} done') == {
        "intent": "leave_balance",
        "confidence": 0.9,
    }
    assert parse_json("no json here") == {}


def test_split_policy_sections():
    chunks = split_policy("# Leave\n\n## Annual\n\n21 days.\n\n## Sick\n\n30 days.", "p.md")
    assert [c.section for c in chunks] == ["Leave > Annual", "Leave > Sick"]


def test_sensitive_message_escalates_without_calling_llm(setup):
    directory, audit = setup
    llm = FakeLLM({"intent": "policy_question", "confidence": 0.99})
    _, _, out = run(llm, directory, audit, "I want to file a harassment complaint")
    assert out["escalated"] is True and out["ticket"].startswith("HR-")
    assert llm.calls == 0
    assert [e["step"] for e in audit.events("t1")] == ["guard", "escalate"]


def test_low_confidence_escalates(setup):
    directory, audit = setup
    _, _, out = run(FakeLLM({"intent": "leave_balance", "confidence": 0.3}), directory, audit, "hmm leave?")
    assert out["escalated"] is True


def test_balance_in_arabic(setup):
    directory, audit = setup
    _, _, out = run(FakeLLM({"intent": "leave_balance", "confidence": 0.95}), directory, audit, "كم رصيد إجازتي؟")
    assert "10" in out["response"] and "الإجازة السنوية" in out["response"]


def test_policy_answer_is_cited(setup):
    directory, audit = setup
    _, _, out = run(FakeLLM({"intent": "policy_question", "confidence": 0.9}), directory, audit, "How many days?")
    assert out["response"] == "Employees get 21 days [1]."


def test_policy_without_evidence_escalates(setup):
    directory, audit = setup
    llm = FakeLLM({"intent": "policy_question", "confidence": 0.9}, answer="INSUFFICIENT_EVIDENCE")
    _, _, out = run(llm, directory, audit, "What is the gym policy?")
    assert out["escalated"] is True


def test_leave_request_waits_for_human_then_applies(setup):
    directory, audit = setup
    cls = {"intent": "leave_request", "confidence": 0.9, "leave_type": "annual", "days": 3, "start_date": "2027-01-10"}
    graph, config, out = run(FakeLLM(cls), directory, audit, "I want 3 days annual leave from 10 Jan")
    assert "__interrupt__" in out
    assert directory.balance("E001", "annual") == 10  # nothing changes before approval
    final = graph.invoke(Command(resume={"approved": True, "approver": "hr1"}), config)
    assert "Remaining balance: 7" in final["response"]
    assert directory.balance("E001", "annual") == 7
    assert audit.events("t1")[-1]["step"] == "hr_approval"


def test_rejected_request_keeps_balance(setup):
    directory, audit = setup
    cls = {"intent": "leave_request", "confidence": 0.9, "leave_type": "annual", "days": 2, "start_date": "2027-02-01"}
    graph, config, _ = run(FakeLLM(cls), directory, audit, "2 days leave from 1 Feb")
    final = graph.invoke(Command(resume={"approved": False, "note": "Project deadline"}), config)
    assert "Project deadline" in final["response"]
    assert directory.balance("E001", "annual") == 10


def test_insufficient_balance_needs_no_approval(setup):
    directory, audit = setup
    cls = {"intent": "leave_request", "confidence": 0.9, "leave_type": "annual", "days": 15, "start_date": "2027-03-01"}
    _, _, out = run(FakeLLM(cls), directory, audit, "15 days leave please")
    assert "__interrupt__" not in out
    assert "have 10" in out["response"]


def test_merge_hits_keeps_best_score_once():
    a = PolicyChunk("p.md", "Leave", "x")
    b = PolicyChunk("e.md", "Expenses", "y")
    merged = merge_hits([[(a, 0.5), (b, 0.4)], [(b, 0.9)]], k=4)
    assert merged == [(b, 0.9), (a, 0.5)]


def test_unknown_employee_escalates(setup):
    directory, audit = setup
    _, _, out = run(FakeLLM({"intent": "leave_balance", "confidence": 0.9}), directory, audit, "balance?", employee="E999")
    assert out["escalated"] is True
