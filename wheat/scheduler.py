"""Scheduler for timed message delivery to the agent or human.

Manages a `scheduled_messages` SQLite table and a background asyncio
loop that checks for due messages every N seconds.  When a message
fires it is either delivered directly to the human (via MessageSender)
or fed through the Orchestrator first (target="agent").
"""

from __future__ import annotations

import asyncio
import logging
import re
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from wheat.models import ScheduledMessage

if TYPE_CHECKING:
    from wheat.message_sender import MessageSender
    from wheat.orchestrator import Orchestrator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Interval parsing
# ---------------------------------------------------------------------------

_INTERVAL_RE = re.compile(r"^(\d+)\s*([smhdw])$", re.IGNORECASE)

_UNIT_SECONDS = {
    "s": 1,
    "m": 60,
    "h": 3600,
    "d": 86400,
    "w": 604800,
}


def parse_interval(text: str) -> int | None:
    """Parse a human-friendly interval like '30m' or '2d' into seconds.

    Returns None if the string cannot be parsed.
    """
    m = _INTERVAL_RE.match(text.strip())
    if not m:
        return None
    amount = int(m.group(1))
    unit = m.group(2).lower()
    return amount * _UNIT_SECONDS[unit]


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


class Scheduler:
    """Persistent scheduler backed by SQLite."""

    def __init__(self, db_path: str = "memories.db") -> None:
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self._init_schema()
        self._orchestrator: Orchestrator | None = None
        self._sender: MessageSender | None = None

    # ── Schema ────────────────────────────────────────────────────

    def _init_schema(self) -> None:
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS scheduled_messages (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                target TEXT NOT NULL,
                schedule_type TEXT NOT NULL,
                next_run_at TEXT NOT NULL,
                interval_seconds INTEGER,
                end_at TEXT,
                created_at TEXT NOT NULL,
                last_run_at TEXT,
                run_count INTEGER DEFAULT 0
            )
        """)
        self.db.commit()

    # ── Late bindings ─────────────────────────────────────────────

    def set_orchestrator(self, orchestrator: Orchestrator) -> None:
        self._orchestrator = orchestrator

    def set_sender(self, sender: MessageSender) -> None:
        self._sender = sender

    # ── CRUD ──────────────────────────────────────────────────────

    def add(
        self,
        content: str,
        target: str,
        run_at: datetime,
        interval_seconds: int | None = None,
        end_at: datetime | None = None,
    ) -> str:
        """Add a scheduled message. Returns the message ID."""
        msg_id = str(uuid.uuid4())[:8]
        schedule_type = "recurring" if interval_seconds else "once"
        now = datetime.now(timezone.utc)

        self.db.execute(
            """INSERT INTO scheduled_messages
               (id, content, target, schedule_type, next_run_at,
                interval_seconds, end_at, created_at, last_run_at, run_count)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                msg_id,
                content,
                target,
                schedule_type,
                run_at.isoformat(),
                interval_seconds,
                end_at.isoformat() if end_at else None,
                now.isoformat(),
                None,
                0,
            ),
        )
        self.db.commit()
        return msg_id

    def list_all(self) -> list[ScheduledMessage]:
        """Return all scheduled messages."""
        rows = self.db.execute(
            "SELECT * FROM scheduled_messages ORDER BY next_run_at"
        ).fetchall()
        return [self._row_to_message(r) for r in rows]

    def delete(self, message_id: str) -> bool:
        """Delete a scheduled message by ID."""
        deleted = self.db.execute(
            "DELETE FROM scheduled_messages WHERE id = ?", (message_id,)
        ).rowcount
        self.db.commit()
        return deleted > 0

    # ── Background loop ───────────────────────────────────────────

    async def start(self, check_interval: float = 30.0) -> None:
        """Run the scheduler loop. Call via asyncio.create_task()."""
        logger.info("Scheduler started (check every %.0fs)", check_interval)
        while True:
            try:
                await self._check_and_dispatch()
            except Exception:
                logger.exception("Scheduler tick error")
            await asyncio.sleep(check_interval)

    async def _check_and_dispatch(self) -> None:
        """Find and dispatch all due messages."""
        now = datetime.now(timezone.utc)
        rows = self.db.execute(
            "SELECT * FROM scheduled_messages WHERE next_run_at <= ?",
            (now.isoformat(),),
        ).fetchall()

        for row in rows:
            msg = self._row_to_message(row)
            await self._dispatch(msg)
            self._advance_or_delete(msg, now)

    async def _dispatch(self, msg: ScheduledMessage) -> None:
        """Deliver a single due message."""
        if msg.target == "human":
            if self._sender:
                await self._sender.send_to_human(msg.content)
            else:
                logger.warning("No sender configured; dropping human message %s", msg.id)

        elif msg.target == "agent":
            if self._orchestrator and self._sender:
                try:
                    response, _cost = await self._orchestrator.run(
                        f"[Scheduled reminder] {msg.content}"
                    )
                    await self._sender.send_to_human(response)
                except Exception:
                    logger.exception("Orchestrator run failed for scheduled message %s", msg.id)
            else:
                logger.warning("No orchestrator/sender; dropping agent message %s", msg.id)

    def _advance_or_delete(self, msg: ScheduledMessage, now: datetime) -> None:
        """After firing, either advance the next_run_at or delete."""
        if msg.schedule_type == "once":
            self.db.execute(
                "DELETE FROM scheduled_messages WHERE id = ?", (msg.id,)
            )
        elif msg.schedule_type == "recurring" and msg.interval_seconds:
            next_run = now + timedelta(seconds=msg.interval_seconds)
            if msg.end_at and next_run > msg.end_at:
                self.db.execute(
                    "DELETE FROM scheduled_messages WHERE id = ?", (msg.id,)
                )
            else:
                self.db.execute(
                    """UPDATE scheduled_messages
                       SET next_run_at = ?, last_run_at = ?, run_count = run_count + 1
                       WHERE id = ?""",
                    (next_run.isoformat(), now.isoformat(), msg.id),
                )
        self.db.commit()

    # ── Helpers ───────────────────────────────────────────────────

    @staticmethod
    def _row_to_message(row: tuple) -> ScheduledMessage:  # type: ignore[type-arg]
        def _dt(val: str | None) -> datetime | None:
            if val is None:
                return None
            dt = datetime.fromisoformat(val)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt

        return ScheduledMessage(
            id=row[0],
            content=row[1],
            target=row[2],
            schedule_type=row[3],
            next_run_at=_dt(row[4]) or datetime.now(timezone.utc),
            interval_seconds=row[5],
            end_at=_dt(row[6]),
            created_at=_dt(row[7]) or datetime.now(timezone.utc),
            last_run_at=_dt(row[8]),
            run_count=row[9],
        )

    def close(self) -> None:
        """Close the database connection."""
        self.db.close()
