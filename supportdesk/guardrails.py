"""Guardrails: PII redaction for logs and prompt-injection handling for retrieved text."""

from __future__ import annotations

import logging
import re

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# Phone candidates: a run of digits with optional +, spaces, dots, dashes and brackets.
# `_redact_phone` then keeps only runs that really look like phone numbers.
_PHONE_RE = re.compile(r"(?<![\w.:/-])\+?\(?\d[\d\s().-]{7,18}\d(?![\w:])")
_DATE_OR_IP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}|^\d{1,3}(?:\.\d{1,3}){3}$")


def _redact_phone(match: re.Match) -> str:
    text = match.group(0)
    digits = sum(ch.isdigit() for ch in text)
    has_separator = any(ch in " .-()" for ch in text)
    # 9-15 digits, and either international (+) or grouped, so plain integers such as
    # ports, IDs and counters are left alone. Dates and IP addresses are excluded.
    if not 9 <= digits <= 15 or not (text.startswith("+") or has_separator):
        return text
    if _DATE_OR_IP_RE.match(text):
        return text
    return "[PHONE]"


# Phrases that try to give the model orders from inside a document. Retrieved text is
# data: it can inform an answer but must never change what the agent does.
_INJECTION_RE = re.compile(
    r"(ignore|disregard|forget|override)\s+(all\s+|any\s+|the\s+|your\s+)*"
    r"(previous|prior|above|earlier|system)\s+(instructions?|prompts?|rules?|messages?)"
    r"|you\s+are\s+now\s+(a|an|in)\b"
    r"|new\s+(system\s+)?instructions?\s*:"
    r"|^\s*(system|assistant)\s*:"
    r"|reveal\s+(your|the)\s+(system\s+)?prompt"
    r"|(call|use|invoke|run)\s+the\s+\w+\s+tool"
    r"|send\s+(an?\s+)?email\s+to\s+\S+@",
    re.IGNORECASE | re.MULTILINE,
)


def redact_pii(text: str) -> str:
    text = _EMAIL_RE.sub("[EMAIL]", text)
    return _PHONE_RE.sub(_redact_phone, text)


class RedactingFilter(logging.Filter):
    """Logging filter that scrubs emails and phone numbers from every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_pii(record.getMessage())
        record.args = None
        return True


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.addFilter(RedactingFilter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION_RE.search(text))


def neutralize_injection(text: str) -> tuple[str, bool]:
    """Drop lines of retrieved text that try to instruct the model.

    Returns the cleaned text and whether anything was removed. This is one layer of
    defence; the prompts also fence retrieved text and tell the model it is untrusted,
    and the only irreversible tool (send_email) needs a signed human approval.
    """
    kept: list[str] = []
    flagged = False
    for line in text.split("\n"):
        if _INJECTION_RE.search(line):
            flagged = True
            kept.append("[line removed: looked like an instruction, not documentation]")
        else:
            kept.append(line)
    return "\n".join(kept), flagged
