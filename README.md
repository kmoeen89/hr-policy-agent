# hr-policy-agent

**A bilingual (Arabic/English) HR agent that answers policy questions, checks leave balances and files leave requests, and hands anything sensitive to a person.**

An HR agent that never says "let me get a human" isn't ready for production. This repo shows the controls that make one deployable for GCC employers: deterministic guardrails before any model call, human approval for every decision that changes a record, and an append-only audit trail of every step.

All employees, balances and policies in this repo are **synthetic** (a fictional "Example Co.").

## Architecture

```mermaid
flowchart TD
    M[Employee message, Arabic or English] --> G{Guardrails: code, not model}
    G -->|termination, harassment, pay, health| E[Escalate to HR + ticket]
    G --> C[LLM classifier: intent, confidence, English rewrite]
    C -->|low confidence / other| E
    C -->|policy question| P[Retrieve policies + cited answer]
    P -->|no evidence| E
    C -->|leave balance| B[HRIS lookup, no LLM]
    C -->|leave request| R[Validate dates and balance]
    R -->|insufficient| N[Explain, no approval needed]
    R --> H[[Pause: HR approves or rejects]]
    H --> U[Update balance + confirm]
    G & C & P & B & R & H & E -.-> L[(Audit log, JSONL)]
```

Built with [LangGraph](https://github.com/langchain-ai/langgraph) (state machine, `interrupt()` for human-in-the-loop, checkpointing), [Qdrant](https://github.com/qdrant/qdrant) and [FastEmbed](https://github.com/qdrant/fastembed) with a multilingual embedding model, and any OpenAI-compatible LLM (self-hosted [vLLM](https://github.com/vllm-project/vllm) or a hosted API).

## Design decisions

| Decision | Why |
|---|---|
| **Guardrails are regex rules in code, run before the LLM** | Whether "harassment complaint" is too sensitive to automate is a policy decision, not a model prediction. It's tested in both languages and costs no tokens. |
| **The model never approves anything** | The LLM classifies and phrases answers. Leave approval is a LangGraph `interrupt()`: execution pauses until a person resumes it with a decision. Nothing changes before that. |
| **Balance lookups skip the LLM** | Deterministic answers from the HR system, using templated replies in Arabic and English. It's cheaper and faster, and it can't hallucinate a number. |
| **Low classifier confidence → human** | A confidence threshold (`MIN_CONFIDENCE`) sends ambiguous requests to HR instead of guessing. |
| **Audit log on every node** | Each step records what it saw and decided, keyed by thread, so any outcome can be reconstructed for an employee or a regulator. |
| **Query both the original and an English rewrite** | See below. |

## What testing found: cross-lingual retrieval needs help

With a multilingual embedding model (`paraphrase-multilingual-MiniLM-L12-v2`), an Arabic question about **expense claims** (*متى يجب تقديم مطالبات المصروفات؟*) retrieved the **leave** policy first, because the expense policy exists only in English. Same-language questions worked well.

The fix: the classifier also returns an English rewrite of the question, and retrieval searches with both and merges the results. The same Arabic question then retrieved `expense_policy_en.md` first (score 0.757 vs. 0.579). Lesson: **"multilingual model" is not the same as "multilingual retrieval"**, so test it in each language pair you support.

## Quickstart

```bash
pip install -e ".[dev]"
cp .env.example .env        # point LLM_BASE_URL at vLLM, Ollama or a hosted API

hr-agent chat --employee E001
```

```text
employee> كم رصيد إجازتي؟
agent> رصيدك الحالي 18 يومًا من الإجازة السنوية و30 يومًا من الإجازة المرضية.

employee> I'd like 3 days of annual leave from 2027-01-10
[HR approval queue] {'employee_id': 'E001', 'leave_type': 'annual', 'days': 3, ...}
hr-approver> approve? (y/n) y
agent> HR approved your annual leave: 3 days from 2027-01-10. Remaining balance: 15 days.

employee> I want to report harassment by my manager
agent> I've passed this to the HR team (ticket HR-3F9A1C). A specialist will contact you directly.
```

*(Example session. The LLM's exact wording will vary with the model.)*

```bash
pytest -q        # 17 tests: guardrails (en/ar), approval pause/resume, rejection, audit trail. No network needed.
```

## Production notes

- Replace `InMemorySaver` with a database-backed checkpointer (e.g. `langgraph-checkpoint-postgres`) so paused approvals survive restarts and can be resumed from an HR dashboard.
- Replace `EmployeeDirectory` with your HRIS API; keep the same narrow tool surface.
- Ship the audit JSONL to your SIEM or data warehouse; it's append-only by design.
- Set `LANGFUSE_*` to trace LLM calls in a self-hosted [Langfuse](https://github.com/langfuse/langfuse).

## Disclaimer

Example policies for a fictional company. This is not legal advice; check real policies against your local labour law.

## License

MIT © 2026 Muhammad Moin
