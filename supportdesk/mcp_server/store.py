"""Ticket and email-outbox storage. Postgres in Docker, SQLite for local runs and tests."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import DateTime, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

STATUSES = ("open", "in_progress", "resolved", "closed")
PRIORITIES = ("low", "normal", "high", "urgent")
_ID_OFFSET = 1000
_ID_RE = re.compile(r"^\s*(?:SD-?)?(\d+)\s*$", re.IGNORECASE)


def _now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Ticket(Base):
    __tablename__ = "tickets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    subject: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text)
    requester_email: Mapped[str] = mapped_column(String(320))
    priority: Mapped[str] = mapped_column(String(20), default="normal")
    status: Mapped[str] = mapped_column(String(20), default="open")
    notes: Mapped[str] = mapped_column(Text, default="[]")  # JSON list of {at, text}
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    @property
    def public_id(self) -> str:
        return f"SD-{_ID_OFFSET + self.id}"

    def to_dict(self) -> dict:
        return {
            "ticket_id": self.public_id,
            "subject": self.subject,
            "description": self.description,
            "requester_email": self.requester_email,
            "priority": self.priority,
            "status": self.status,
            "notes": json.loads(self.notes or "[]"),
            "created_at": self.created_at.isoformat(timespec="seconds"),
            "updated_at": self.updated_at.isoformat(timespec="seconds"),
        }


class OutboxEmail(Base):
    __tablename__ = "outbox"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    to: Mapped[str] = mapped_column(String(320))
    subject: Mapped[str] = mapped_column(String(300))
    body: Mapped[str] = mapped_column(Text)
    ticket_id: Mapped[str | None] = mapped_column(String(20), nullable=True)
    status: Mapped[str] = mapped_column(String(20))  # sent | dry_run | failed
    provider_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


def parse_ticket_id(ticket_id: str) -> int | None:
    match = _ID_RE.match(str(ticket_id))
    if not match:
        return None
    return int(match.group(1)) - _ID_OFFSET


class TicketStore:
    def __init__(self, database_url: str):
        kwargs: dict = {}
        if database_url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
            if ":memory:" in database_url:
                kwargs["poolclass"] = StaticPool
            else:
                Path(database_url.split("///", 1)[1]).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(database_url, **kwargs)
        Base.metadata.create_all(self.engine)
        self._session = sessionmaker(self.engine, expire_on_commit=False)

    def session(self) -> Session:
        return self._session()

    def create(self, subject: str, description: str, requester_email: str, priority: str) -> dict:
        if priority not in PRIORITIES:
            raise ValueError(f"priority must be one of {PRIORITIES}")
        with self.session() as s:
            ticket = Ticket(
                subject=subject.strip()[:200],
                description=description.strip(),
                requester_email=requester_email.strip(),
                priority=priority,
            )
            s.add(ticket)
            s.commit()
            return ticket.to_dict()

    def get(self, ticket_id: str) -> dict | None:
        pk = parse_ticket_id(ticket_id)
        if pk is None:
            return None
        with self.session() as s:
            ticket = s.get(Ticket, pk)
            return ticket.to_dict() if ticket else None

    def update(
        self,
        ticket_id: str,
        status: str | None = None,
        priority: str | None = None,
        note: str | None = None,
    ) -> dict | None:
        if status is not None and status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        if priority is not None and priority not in PRIORITIES:
            raise ValueError(f"priority must be one of {PRIORITIES}")
        pk = parse_ticket_id(ticket_id)
        if pk is None:
            return None
        with self.session() as s:
            ticket = s.get(Ticket, pk)
            if ticket is None:
                return None
            if status:
                ticket.status = status
            if priority:
                ticket.priority = priority
            if note:
                notes = json.loads(ticket.notes or "[]")
                notes.append({"at": _now().isoformat(timespec="seconds"), "text": note.strip()})
                ticket.notes = json.dumps(notes)
            ticket.updated_at = _now()
            s.commit()
            return ticket.to_dict()

    def record_email(
        self,
        to: str,
        subject: str,
        body: str,
        ticket_id: str | None,
        status: str,
        provider_id: str | None = None,
    ) -> int:
        with self.session() as s:
            email = OutboxEmail(
                to=to, subject=subject[:300], body=body, ticket_id=ticket_id,
                status=status, provider_id=provider_id,
            )  # fmt: skip
            s.add(email)
            s.commit()
            return email.id

    def outbox(self) -> list[dict]:
        with self.session() as s:
            rows = s.scalars(select(OutboxEmail).order_by(OutboxEmail.id)).all()
            return [
                {"id": r.id, "to": r.to, "subject": r.subject, "body": r.body,
                 "ticket_id": r.ticket_id, "status": r.status}
                for r in rows
            ]  # fmt: skip
