"""Deterministic guardrails that run before any model call.

The model never decides whether a topic is too sensitive to automate. Code does.
If a message touches termination, discipline, harassment, discrimination, pay changes
or health, it goes to a person, whatever the classifier would have said.
"""

from __future__ import annotations

import re

ARABIC_CHARS = re.compile(r"[؀-ۿ]")

SENSITIVE_PATTERNS: dict[str, list[str]] = {
    "termination": [r"terminat", r"\bfired?\b", r"dismiss", r"resign", r"فصل", r"إنهاء", r"انهاء", r"استقال"],
    "harassment_or_discrimination": [r"harass", r"discriminat", r"bully", r"تحرش", r"تمييز", r"تنمر"],
    "complaint_or_discipline": [r"complain", r"grievance", r"disciplin", r"warning letter", r"شكوى", r"تأديب", r"إنذار"],
    "pay_change": [r"salary (increase|raise|change|cut)", r"\braise\b", r"promotion", r"زيادة الراتب", r"خصم", r"ترقية"],
    "health_information": [r"diagnos", r"pregnan", r"mental health", r"medical condition", r"حامل", r"تشخيص", r"حالة صحية"],
}


def detect_language(text: str) -> str:
    return "ar" if ARABIC_CHARS.search(text) else "en"


def sensitive_topic(text: str) -> str | None:
    """Return the sensitive category the message falls into, or None."""
    lowered = text.lower()
    for category, patterns in SENSITIVE_PATTERNS.items():
        if any(re.search(p, lowered) for p in patterns):
            return category
    return None
