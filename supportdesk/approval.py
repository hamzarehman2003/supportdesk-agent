"""Signed human approvals for outgoing email.

The agent pauses before `send_email` and a human approves the exact draft. On approval
the agent side signs (to, subject, body) with a shared secret. The MCP server verifies
the signature, so an email cannot be sent by a client that skipped the approval step,
and an approved draft cannot be altered afterwards.
"""

from __future__ import annotations

import hashlib
import hmac
import json


def _message(to: str, subject: str, body: str) -> bytes:
    return json.dumps([to.strip().lower(), subject, body], ensure_ascii=False).encode("utf-8")


def sign_approval(to: str, subject: str, body: str, secret: str) -> str:
    return hmac.new(secret.encode("utf-8"), _message(to, subject, body), hashlib.sha256).hexdigest()


def verify_approval(to: str, subject: str, body: str, token: str, secret: str) -> bool:
    return hmac.compare_digest(sign_approval(to, subject, body, secret), token or "")
