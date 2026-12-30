"""PostgreSQL audit logger for GovernAI-SE governance events."""
from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

from governance import gate

ENV_PATH = Path(__file__).resolve().parents[1] / ".env"

_MAX_TEXT_LEN = 500
_SECRET_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(postgres(?:ql)?://)[^\s@]+@", re.IGNORECASE), r"\1***@"),
    (
        re.compile(
            r"\b(password|passwd|secret|token|api_key|database_url)\s*=\s*\S+",
            re.IGNORECASE,
        ),
        r"\1=[REDACTED]",
    ),
    (re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), "[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{10,}"), "[REDACTED]"),
    (re.compile(r"\bsk-[0-9A-Za-z\-_]{10,}"), "[REDACTED]"),
)

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS audit_logs (
    id BIGSERIAL PRIMARY KEY,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    agent TEXT NOT NULL,
    tool TEXT NOT NULL,
    action TEXT NOT NULL,
    risk TEXT NOT NULL,
    decision TEXT NOT NULL,
    reason TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_logs_timestamp
    ON audit_logs (timestamp DESC, id DESC);
"""

_INSERT_SQL = """
INSERT INTO audit_logs (timestamp, agent, tool, action, risk, decision, reason)
VALUES (%s, %s, %s, %s, %s, %s, %s)
RETURNING id;
"""

_SELECT_SQL = """
SELECT id, timestamp, agent, tool, action, risk, decision, reason
FROM audit_logs
ORDER BY timestamp DESC, id DESC
LIMIT %s;
"""


def _load_database_url() -> str:
    """Load DATABASE_URL from backend/.env or environment without printing it."""
    load_dotenv(ENV_PATH, override=False)
    dsn = os.getenv("DATABASE_URL", "").strip()
    if not dsn:
        raise gate.AuditLogError("DATABASE_URL is not configured.")
    return dsn


def _sanitize_text(value: Any, *, max_len: int = _MAX_TEXT_LEN, dsn: str = "") -> str:
    text = "" if value is None else str(value)
    text = text.replace("\r", " ").replace("\n", " ").strip()
    if dsn:
        text = text.replace(dsn, "[REDACTED]")
    env_dsn = os.getenv("DATABASE_URL", "").strip()
    if env_dsn:
        text = text.replace(env_dsn, "[REDACTED]")
    for pattern, replacement in _SECRET_RULES:
        text = pattern.sub(replacement, text)
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


def _parse_timestamp(raw_ts: Any) -> datetime:
    if isinstance(raw_ts, datetime):
        return raw_ts if raw_ts.tzinfo else raw_ts.replace(tzinfo=timezone.utc)
    if isinstance(raw_ts, str) and raw_ts.strip():
        parsed = datetime.fromisoformat(raw_ts.strip())
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc)


class PostgresAuditLogger:
    """Fail-closed PostgreSQL audit logger writing to the audit_logs table."""

    def __init__(self, dsn: str, *, connect_timeout: int = 5) -> None:
        if not isinstance(dsn, str) or not dsn.strip():
            raise gate.AuditLogError("Invalid DATABASE_URL.")
        self._dsn = dsn.strip()
        self._connect_timeout = connect_timeout

    def _connect(self, *, dict_rows: bool = False) -> psycopg.Connection[Any]:
        try:
            kwargs: dict[str, Any] = {"connect_timeout": self._connect_timeout}
            if dict_rows:
                kwargs["row_factory"] = dict_row
            return psycopg.connect(self._dsn, **kwargs)
        except Exception as exc:
            raise gate.AuditLogError(
                f"PostgreSQL audit connection failed ({type(exc).__name__})."
            ) from None

    def ensure_schema(self) -> None:
        """Create audit_logs table and index if they do not exist yet."""
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(_CREATE_TABLE_SQL)
                conn.commit()
        except gate.AuditLogError:
            raise
        except Exception as exc:
            raise gate.AuditLogError(
                f"PostgreSQL audit schema initialization failed ({type(exc).__name__})."
            ) from None

    def log_event(self, event: dict[str, Any]) -> int:
        """Persist a single sanitized governance event to audit_logs."""
        if not isinstance(event, dict):
            raise gate.AuditLogError("Audit event must be a mapping.")

        required = ("agent", "tool", "action", "risk", "decision")
        for key in required:
            val = event.get(key)
            if not isinstance(val, str) or not val.strip():
                raise gate.AuditLogError(f"Audit event missing required field '{key}'.")

        timestamp = _parse_timestamp(event.get("timestamp"))
        agent = _sanitize_text(event["agent"], max_len=64, dsn=self._dsn)
        tool = _sanitize_text(event["tool"], max_len=64, dsn=self._dsn)
        action = _sanitize_text(event["action"], max_len=256, dsn=self._dsn)
        risk = _sanitize_text(event["risk"], max_len=32, dsn=self._dsn)
        decision = _sanitize_text(event["decision"], max_len=64, dsn=self._dsn)
        reason = _sanitize_text(event.get("reason", ""), max_len=500, dsn=self._dsn)

        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        _INSERT_SQL,
                        (timestamp, agent, tool, action, risk, decision, reason),
                    )
                    row = cur.fetchone()
                conn.commit()
                if row is None:
                    raise gate.AuditLogError("Audit insert returned no id.")
                return int(row[0])
        except gate.AuditLogError:
            raise
        except Exception as exc:
            raise gate.AuditLogError(
                f"PostgreSQL audit insert failed ({type(exc).__name__})."
            ) from None

    def __call__(self, event: dict[str, Any]) -> None:
        self.log_event(event)

    def fetch_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        """Read recent audit log rows ordered newest first."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer.")
        safe_limit = min(limit, 1000)
        try:
            with self._connect(dict_rows=True) as conn:
                with conn.cursor() as cur:
                    cur.execute(_SELECT_SQL, (safe_limit,))
                    rows = cur.fetchall()
        except gate.AuditLogError:
            raise
        except Exception as exc:
            raise gate.AuditLogError(
                f"PostgreSQL audit query failed ({type(exc).__name__})."
            ) from None

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            ts = item.get("timestamp")
            if isinstance(ts, datetime):
                item["timestamp"] = ts.isoformat()
            results.append(item)
        return results


def init_audit(
    dsn: str | None = None,
    *,
    ensure_schema: bool = True,
    wire_gate: bool = True,
    connect_timeout: int = 5,
) -> PostgresAuditLogger:
    """Explicitly initialize PostgreSQL audit logging and bind gate.DEFAULT_AUDIT_LOGGER."""
    resolved_dsn = (
        dsn.strip() if isinstance(dsn, str) and dsn.strip() else _load_database_url()
    )
    logger = PostgresAuditLogger(resolved_dsn, connect_timeout=connect_timeout)
    if wire_gate:
        gate.DEFAULT_AUDIT_LOGGER = logger
    if ensure_schema:
        logger.ensure_schema()
    return logger
