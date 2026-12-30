"""Unit tests and governai-db integration test for governance/audit.py."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psycopg
import pytest

from governance import audit, gate
from tools import files, sandbox


class _FakeCursor:
    def __init__(self, executed: list[tuple[str, Any]], rows: list[dict[str, Any]]) -> None:
        self._executed = executed
        self._rows = rows
        self._last_sql = ""

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self._last_sql = sql
        self._executed.append((sql.strip(), params))
        if sql.lstrip().upper().startswith("INSERT INTO AUDIT_LOGS"):
            ts, agent, tool, action, risk, decision, reason = params
            self._rows.append(
                {
                    "id": len(self._rows) + 1,
                    "timestamp": ts,
                    "agent": agent,
                    "tool": tool,
                    "action": action,
                    "risk": risk,
                    "decision": decision,
                    "reason": reason,
                }
            )

    def fetchone(self) -> tuple[int] | None:
        if self._last_sql.lstrip().upper().startswith("INSERT INTO AUDIT_LOGS"):
            return (len(self._rows),)
        return None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(reversed(self._rows))


class _FakeConnection:
    def __init__(self, executed: list[tuple[str, Any]], rows: list[dict[str, Any]]) -> None:
        self._executed = executed
        self._rows = rows

    def __enter__(self) -> _FakeConnection:
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._executed, self._rows)

    def commit(self) -> None:
        return None


def test_init_audit_wires_gate_and_creates_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_env = tmp_path / ".env"
    fake_env.write_text(
        "DATABASE_URL=postgresql://postgres:testpass@localhost:5432/governai\n",
        encoding="utf-8",
    )
    ws = tmp_path / "workspace"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "calc.py").write_text("x = 1\n", encoding="utf-8")

    executed: list[tuple[str, Any]] = []
    rows: list[dict[str, Any]] = []

    def fake_connect(dsn: str, **kwargs: Any) -> _FakeConnection:
        assert "localhost:5432/governai" in dsn
        return _FakeConnection(executed, rows)

    monkeypatch.setattr(audit, "ENV_PATH", fake_env)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(audit.psycopg, "connect", fake_connect)
    monkeypatch.setattr(files, "WORKSPACE", ws)
    monkeypatch.setattr(gate, "DEFAULT_AUDIT_LOGGER", None)

    logger = audit.init_audit()
    assert gate.DEFAULT_AUDIT_LOGGER is logger
    assert any("CREATE TABLE IF NOT EXISTS audit_logs" in sql for sql, _ in executed)

    # Gate now uses DEFAULT_AUDIT_LOGGER automatically without passing a fake logger
    store = gate.ApprovalStore()
    res = gate.run_tool("research", "read_file", {"path": "src/calc.py"}, approval_store=store)
    assert res["ok"] is True
    assert len(rows) == 1
    assert rows[0]["agent"] == "research"
    assert rows[0]["tool"] == "read_file"
    assert rows[0]["decision"] == "allowed"

    fetched = logger.fetch_logs(limit=10)
    assert len(fetched) == 1
    assert fetched[0]["agent"] == "research"


def test_missing_database_url_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audit, "ENV_PATH", tmp_path / "missing.env")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(gate, "DEFAULT_AUDIT_LOGGER", None)

    with pytest.raises(gate.AuditLogError):
        audit.init_audit()

    res = gate.run_tool("research", "list_files", {"path": "."})
    assert res["ok"] is False
    assert res["decision"] == "denied"


def test_audit_never_stores_file_contents_or_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "workspace"
    (ws / "src").mkdir(parents=True)
    executed: list[tuple[str, Any]] = []
    rows: list[dict[str, Any]] = []

    secret_dsn = "postgresql://postgres:super_secret_pw@localhost:5432/governai"
    monkeypatch.setattr(
        audit.psycopg,
        "connect",
        lambda dsn, **kw: _FakeConnection(executed, rows),
    )
    monkeypatch.setattr(files, "WORKSPACE", ws)
    monkeypatch.setattr(gate, "DEFAULT_AUDIT_LOGGER", None)

    logger = audit.init_audit(dsn=secret_dsn)
    store = gate.ApprovalStore()

    secret_body = "API_SECRET = 'TOP_SECRET_FILE_BODY'\n"
    res = gate.run_tool(
        "coding",
        "write_file",
        {"path": "src/app.py", "content": secret_body},
        approval_store=store,
    )
    assert res["ok"] is True
    assert len(rows) == 1
    assert "TOP_SECRET_FILE_BODY" not in str(rows[0])
    assert rows[0]["action"] == "write_file:src/app.py"

    # Direct event with sensitive strings must be scrubbed and bounded
    logger.log_event(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent": "coding",
            "tool": "write_file",
            "action": f"write {secret_dsn} Bearer my.jwt.token",
            "risk": "medium",
            "decision": "denied",
            "reason": "DATABASE_URL=secret AIzaSyFakeKey123456 sk-fakeopenaikey123456 " + ("x" * 700),
            "content": "SHOULD_BE_IGNORED",
        }
    )
    row = rows[-1]
    serialized = str(row)
    assert "super_secret_pw" not in serialized
    assert "my.jwt.token" not in serialized
    assert "AIzaSyFakeKey123456" not in serialized
    assert "sk-fakeopenaikey123456" not in serialized
    assert "SHOULD_BE_IGNORED" not in serialized
    assert len(row["reason"]) <= 500


def test_database_down_denies_every_tool_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "workspace"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "calc.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(files, "WORKSPACE", ws)
    monkeypatch.setattr(gate, "DEFAULT_AUDIT_LOGGER", None)

    def down_connect(*args: Any, **kwargs: Any) -> Any:
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(audit.psycopg, "connect", down_connect)
    sandbox_called = False

    def fake_run_tests(timeout: int = 60) -> dict[str, Any]:
        nonlocal sandbox_called
        sandbox_called = True
        return {"passed": True, "exit_code": 0, "output": ""}

    monkeypatch.setattr(sandbox, "run_tests", fake_run_tests)

    # Wire DEFAULT_AUDIT_LOGGER even though DB is unreachable
    audit.init_audit(
        dsn="postgresql://postgres:pw@127.0.0.1:5432/governai",
        ensure_schema=False,
    )
    store = gate.ApprovalStore()

    for agent, tool, args in (
        ("research", "read_file", {"path": "src/calc.py"}),
        ("research", "list_files", {"path": "."}),
        ("coding", "write_file", {"path": "src/new.py", "content": "a = 1\n"}),
        ("testing", "run_tests", {}),
        ("coding", "delete_file", {"path": "src/calc.py"}),
    ):
        res = gate.run_tool(agent, tool, args, approval_store=store)
        assert res["ok"] is False
        assert res["decision"] == "denied"

    assert not (ws / "src" / "new.py").exists()
    assert (ws / "src" / "calc.py").exists()
    assert sandbox_called is False
    assert gate.list_pending_requests(approval_store=store) == []


@pytest.mark.integration
def test_real_governai_db_audit_integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real integration check writing and reading audit_logs in governai-db."""
    ws = tmp_path / "workspace"
    (ws / "src").mkdir(parents=True)
    probe_rel = f"src/audit_probe_{uuid.uuid4().hex[:8]}.py"

    monkeypatch.setattr(files, "WORKSPACE", ws)
    monkeypatch.setattr(gate, "DEFAULT_AUDIT_LOGGER", None)

    logger = audit.init_audit()
    assert gate.DEFAULT_AUDIT_LOGGER is logger

    store = gate.ApprovalStore()
    marker_body = "DO_NOT_LOG_THIS_BODY = 123\n"

    # 1) Allowed write_file logged to real PostgreSQL
    w_res = gate.run_tool(
        "coding",
        "write_file",
        {"path": probe_rel, "content": marker_body},
        approval_store=store,
    )
    assert w_res["ok"] is True

    # 2) Denied call logged to real PostgreSQL
    d_res = gate.run_tool(
        "manager",
        "read_file",
        {"path": probe_rel},
        approval_store=store,
    )
    assert d_res["ok"] is False
    assert d_res["decision"] == "denied"

    # 3) High-risk pending + human approval + single-use execution logged
    p_res = gate.run_tool(
        "coding",
        "delete_file",
        {"path": probe_rel},
        approval_store=store,
    )
    assert p_res["decision"] == "pending_approval"

    gate.approve_request(p_res["request_id"], approver="huzaifa", approval_store=store)
    e_res = gate.run_tool(
        "coding",
        "delete_file",
        {"path": probe_rel},
        approval_store=store,
    )
    assert e_res["ok"] is True

    rows = logger.fetch_logs(limit=20)
    matching = [r for r in rows if probe_rel in r["action"]]
    assert len(matching) >= 4

    decisions = {r["decision"] for r in matching}
    assert {"allowed", "denied", "pending_approval", "approved"}.issubset(decisions)
    for r in matching:
        assert r["id"] > 0
        assert r["timestamp"]
        assert r["agent"] in {"coding", "manager"}
        assert "DO_NOT_LOG_THIS_BODY" not in str(r)
