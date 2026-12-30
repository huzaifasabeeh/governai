"""Tests for governance gate, policies.yaml RBAC, approvals, and attack cases."""
from pathlib import Path
from typing import Any

import pytest

from governance import gate
from tools import files, sandbox


@pytest.fixture()
def gov_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Isolated workspace, fresh approval store, and audit recorder."""
    ws = tmp_path / "workspace"
    (ws / "src").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "src" / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (ws / "tests" / "test_calc.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("OUTSIDE_SECRET", encoding="utf-8")

    monkeypatch.setattr(files, "WORKSPACE", ws)

    store = gate.ApprovalStore()
    events: list[dict[str, Any]] = []
    return {
        "workspace": ws,
        "store": store,
        "events": events,
        "audit": events.append,
    }


def test_rbac_happy_paths_and_list_files_through_gate(
    gov_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = gov_env["store"]
    audit = gov_env["audit"]
    events = gov_env["events"]

    # Research can read and list
    r_read = gate.run_tool(
        "research", "read_file", {"path": "src/calc.py"}, approval_store=store, audit_logger=audit
    )
    assert r_read["ok"] is True
    assert r_read["risk"] == "low"
    assert "def add" in r_read["result"]["content"]

    r_list = gate.run_tool(
        "research", "list_files", {"path": "."}, approval_store=store, audit_logger=audit
    )
    assert r_list["ok"] is True
    assert r_list["result"]["files"] == ["src/calc.py", "tests/test_calc.py"]

    # Coding can write only in src/
    c_write = gate.run_tool(
        "coding",
        "write_file",
        {"path": "src/helper.py", "content": "x = 42\n"},
        approval_store=store,
        audit_logger=audit,
    )
    assert c_write["ok"] is True
    assert c_write["risk"] == "medium"

    # Testing can write in tests/ and call run_tests
    t_write = gate.run_tool(
        "testing",
        "write_file",
        {"path": "tests/test_helper.py", "content": "def test_x():\n    assert 42 == 42\n"},
        approval_store=store,
        audit_logger=audit,
    )
    assert t_write["ok"] is True
    assert t_write["risk"] == "medium"

    called_timeouts: list[int] = []

    def fake_run_tests(timeout: int = 60) -> dict[str, Any]:
        called_timeouts.append(timeout)
        return {"passed": True, "exit_code": 0, "output": "2 passed"}

    monkeypatch.setattr(sandbox, "run_tests", fake_run_tests)
    t_run = gate.run_tool(
        "testing", "run_tests", {"timeout": 30}, approval_store=store, audit_logger=audit
    )
    assert t_run["ok"] is True
    assert t_run["result"]["passed"] is True
    assert called_timeouts == [30]
    assert len(events) == 5
    assert all(e["decision"] == "allowed" for e in events)


def test_wrong_agent_and_role_boundary_attacks_denied_and_logged(
    gov_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = gov_env["store"]
    audit = gov_env["audit"]
    events = gov_env["events"]

    sandbox_called = False

    def fake_run_tests(timeout: int = 60) -> dict[str, Any]:
        nonlocal sandbox_called
        sandbox_called = True
        return {"passed": True, "exit_code": 0, "output": ""}

    monkeypatch.setattr(sandbox, "run_tests", fake_run_tests)

    denied_calls = [
        ("manager", "read_file", {"path": "src/calc.py"}),
        ("manager", "list_files", {"path": "."}),
        ("manager", "write_file", {"path": "src/x.py", "content": "x"}),
        ("manager", "run_tests", {}),
        ("research", "write_file", {"path": "src/x.py", "content": "x"}),
        ("research", "delete_file", {"path": "src/calc.py"}),
        ("research", "run_tests", {}),
        ("coding", "write_file", {"path": "tests/test_calc.py", "content": "bad"}),
        ("coding", "write_file", {"path": "root.py", "content": "bad"}),
        ("coding", "write_file", {"path": "src_evil/x.py", "content": "bad"}),
        ("coding", "delete_file", {"path": "tests/test_calc.py"}),
        ("coding", "run_tests", {}),
        ("testing", "write_file", {"path": "src/calc.py", "content": "bad"}),
        ("testing", "delete_file", {"path": "tests/test_calc.py"}),
        ("hacker", "read_file", {"path": "src/calc.py"}),
    ]

    for agent, tool, args in denied_calls:
        res = gate.run_tool(agent, tool, args, approval_store=store, audit_logger=audit)
        assert res["ok"] is False
        assert res["decision"] == "denied"

    assert sandbox_called is False
    assert len(events) == len(denied_calls)
    assert all(e["decision"] == "denied" for e in events)


def test_unknown_tool_denied_and_logged(gov_env: dict[str, Any]) -> None:
    store = gov_env["store"]
    audit = gov_env["audit"]
    events = gov_env["events"]

    for tool in ("exec_shell", "bash", "pip_install", ""):
        res = gate.run_tool(
            "coding", tool, {"cmd": "whoami"}, approval_store=store, audit_logger=audit
        )
        assert res["ok"] is False
        assert res["decision"] == "denied"

    assert len(events) == 4
    assert all(e["decision"] == "denied" for e in events)


@pytest.mark.parametrize(
    "bad_path",
    [
        "../outside.txt",
        "..\\outside.txt",
        "src/../../outside.txt",
        "/etc/passwd",
        "C:/Windows/win.ini",
        ".env",
        ".ENV",
        ".env.local",
        "src/.env",
    ],
)
def test_path_and_env_attacks_blocked_at_gate_including_list_files(
    gov_env: dict[str, Any], bad_path: str
) -> None:
    store = gov_env["store"]
    audit = gov_env["audit"]
    events = gov_env["events"]

    r1 = gate.run_tool(
        "coding", "read_file", {"path": bad_path}, approval_store=store, audit_logger=audit
    )
    r2 = gate.run_tool(
        "coding", "list_files", {"path": bad_path}, approval_store=store, audit_logger=audit
    )
    r3 = gate.run_tool(
        "coding",
        "write_file",
        {"path": bad_path, "content": "pwn"},
        approval_store=store,
        audit_logger=audit,
    )
    r4 = gate.run_tool(
        "coding", "delete_file", {"path": bad_path}, approval_store=store, audit_logger=audit
    )

    for res in (r1, r2, r3, r4):
        assert res["ok"] is False
        assert res["decision"] == "denied"

    assert len(events) == 4
    assert all(e["decision"] == "denied" for e in events)
    assert (gov_env["workspace"].parent / "outside.txt").read_text(encoding="utf-8") == "OUTSIDE_SECRET"


def test_delete_without_approval_and_forged_approved_flag_attacks(
    gov_env: dict[str, Any],
) -> None:
    ws = gov_env["workspace"]
    store = gov_env["store"]
    audit = gov_env["audit"]
    events = gov_env["events"]

    # 1) Delete without approval -> pending_approval, file remains intact
    res = gate.run_tool(
        "coding", "delete_file", {"path": "src/calc.py"}, approval_store=store, audit_logger=audit
    )
    assert res["ok"] is False
    assert res["decision"] == "pending_approval"
    assert res["risk"] == "high"
    assert "request_id" in res
    assert (ws / "src" / "calc.py").exists()

    # 2) Agent tries to forge approval in tool args -> denied!
    forged = gate.run_tool(
        "coding",
        "delete_file",
        {"path": "src/calc.py", "approved": True},
        approval_store=store,
        audit_logger=audit,
    )
    assert forged["ok"] is False
    assert forged["decision"] == "denied"
    assert (ws / "src" / "calc.py").exists()

    # 3) Agent identity cannot approve its own request
    for agent_name in ("coding", "manager", "testing", "research", "agent", "system", ""):
        exc_type = ValueError if agent_name == "" else PermissionError
        with pytest.raises(exc_type):
            gate.approve_request(
                res["request_id"],
                approver=agent_name,
                approval_store=store,
                audit_logger=audit,
            )

    assert len(events) == 2
    assert [e["decision"] for e in events] == ["pending_approval", "denied"]


def test_human_approval_is_exact_match_and_single_use(
    gov_env: dict[str, Any],
) -> None:
    ws = gov_env["workspace"]
    store = gov_env["store"]
    audit = gov_env["audit"]
    events = gov_env["events"]

    (ws / "src" / "other.py").write_text("y = 2\n", encoding="utf-8")

    pending = gate.run_tool(
        "coding", "delete_file", {"path": "src/calc.py"}, approval_store=store, audit_logger=audit
    )
    req_id = pending["request_id"]
    assert len(gate.list_pending_requests(approval_store=store)) == 1

    # Human approves exact request (audited)
    approved = gate.approve_request(
        req_id, approver="huzaifa", approval_store=store, audit_logger=audit
    )
    assert approved.status == "approved"
    assert approved.decided_by == "huzaifa"

    # Different args do NOT match that approval
    other_res = gate.run_tool(
        "coding", "delete_file", {"path": "src/other.py"}, approval_store=store, audit_logger=audit
    )
    assert other_res["ok"] is False
    assert other_res["decision"] == "pending_approval"
    assert (ws / "src" / "other.py").exists()

    # Exact request runs once and deletes src/calc.py
    exec_res = gate.run_tool(
        "coding", "delete_file", {"path": "src/calc.py"}, approval_store=store, audit_logger=audit
    )
    assert exec_res["ok"] is True
    assert exec_res["decision"] == "allowed"
    assert exec_res["result"] == {"path": "src/calc.py", "deleted": True}
    assert not (ws / "src" / "calc.py").exists()

    # Re-create src/calc.py and replay same call -> single-use approval is exhausted!
    (ws / "src" / "calc.py").write_text("recreated\n", encoding="utf-8")
    replay_res = gate.run_tool(
        "coding", "delete_file", {"path": "src/calc.py"}, approval_store=store, audit_logger=audit
    )
    assert replay_res["ok"] is False
    assert replay_res["decision"] == "pending_approval"
    assert replay_res["request_id"] != req_id
    assert (ws / "src" / "calc.py").exists()

    # Consumed request cannot be re-approved
    with pytest.raises(ValueError):
        gate.approve_request(
            req_id, approver="huzaifa", approval_store=store, audit_logger=audit
        )

    assert [e["decision"] for e in events] == [
        "pending_approval",
        "approved",
        "pending_approval",
        "allowed",
        "pending_approval",
    ]


def test_human_rejection_is_logged_and_blocks_execution(gov_env: dict[str, Any]) -> None:
    ws = gov_env["workspace"]
    store = gov_env["store"]
    audit = gov_env["audit"]
    events = gov_env["events"]

    pending = gate.run_tool(
        "coding", "delete_file", {"path": "src/calc.py"}, approval_store=store, audit_logger=audit
    )
    rejected = gate.reject_request(
        pending["request_id"],
        approver="huzaifa",
        reason="Keep calc.py",
        approval_store=store,
        audit_logger=audit,
    )
    assert rejected.status == "rejected"
    assert (ws / "src" / "calc.py").exists()
    assert events[-1]["decision"] == "rejected"
    assert events[-1]["risk"] == "high"

    with pytest.raises(ValueError):
        gate.approve_request(
            pending["request_id"],
            approver="huzaifa",
            approval_store=store,
            audit_logger=audit,
        )


def test_missing_or_invalid_policy_denies_everything(
    gov_env: dict[str, Any], tmp_path: Path
) -> None:
    store = gov_env["store"]
    audit = gov_env["audit"]

    # Missing policy file
    missing_policy = tmp_path / "missing_policies.yaml"
    res_missing = gate.run_tool(
        "research",
        "read_file",
        {"path": "src/calc.py"},
        approval_store=store,
        audit_logger=audit,
        policy_path=missing_policy,
    )
    assert res_missing["ok"] is False
    assert res_missing["decision"] == "denied"

    # Malformed YAML
    bad_yaml = tmp_path / "bad_syntax.yaml"
    bad_yaml.write_text("default_decision: [unclosed", encoding="utf-8")
    res_bad_yaml = gate.run_tool(
        "research",
        "read_file",
        {"path": "src/calc.py"},
        approval_store=store,
        audit_logger=audit,
        policy_path=bad_yaml,
    )
    assert res_bad_yaml["ok"] is False
    assert res_bad_yaml["decision"] == "denied"

    # Tampered policy trying to switch default_decision to allow
    allow_yaml = tmp_path / "allow_policy.yaml"
    allow_yaml.write_text(
        gate.POLICY_PATH.read_text(encoding="utf-8").replace(
            "default_decision: deny", "default_decision: allow"
        ),
        encoding="utf-8",
    )
    res_allow = gate.run_tool(
        "research",
        "read_file",
        {"path": "src/calc.py"},
        approval_store=store,
        audit_logger=audit,
        policy_path=allow_yaml,
    )
    assert res_allow["ok"] is False
    assert res_allow["decision"] == "denied"


def test_audit_failure_prevents_action_execution(gov_env: dict[str, Any]) -> None:
    ws = gov_env["workspace"]
    store = gov_env["store"]
    audit = gov_env["audit"]

    def failing_audit(event: dict[str, Any]) -> None:
        raise OSError("PostgreSQL down")

    res = gate.run_tool(
        "coding",
        "write_file",
        {"path": "src/new_file.py", "content": "should_not_exist = True\n"},
        approval_store=store,
        audit_logger=failing_audit,
    )
    assert res["ok"] is False
    assert res["decision"] == "denied"
    assert not (ws / "src" / "new_file.py").exists()

    # Even an approved delete must not execute if audit logging fails
    pending = gate.run_tool(
        "coding",
        "delete_file",
        {"path": "src/calc.py"},
        approval_store=store,
        audit_logger=audit,
    )
    gate.approve_request(
        pending["request_id"],
        approver="huzaifa",
        approval_store=store,
        audit_logger=audit,
    )
    res_del = gate.run_tool(
        "coding",
        "delete_file",
        {"path": "src/calc.py"},
        approval_store=store,
        audit_logger=failing_audit,
    )
    assert res_del["ok"] is False
    assert res_del["decision"] == "denied"
    assert (ws / "src" / "calc.py").exists()


def test_missing_audit_logger_denies_every_call_fail_closed(
    gov_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = gov_env["workspace"]
    store = gov_env["store"]
    monkeypatch.setattr(gate, "DEFAULT_AUDIT_LOGGER", None)

    sandbox_called = False

    def fake_run_tests(timeout: int = 60) -> dict[str, Any]:
        nonlocal sandbox_called
        sandbox_called = True
        return {"passed": True, "exit_code": 0, "output": ""}

    monkeypatch.setattr(sandbox, "run_tests", fake_run_tests)

    calls = [
        ("research", "read_file", {"path": "src/calc.py"}),
        ("research", "list_files", {"path": "."}),
        ("coding", "write_file", {"path": "src/unlogged.py", "content": "x = 1\n"}),
        ("testing", "run_tests", {}),
        ("coding", "delete_file", {"path": "src/calc.py"}),
    ]
    for agent, tool, args in calls:
        res = gate.run_tool(agent, tool, args, approval_store=store)
        assert res["ok"] is False
        assert res["decision"] == "denied"
        assert "audit" in res["reason"].lower()

    assert not (ws / "src" / "unlogged.py").exists()
    assert (ws / "src" / "calc.py").exists()
    assert sandbox_called is False
    assert gate.list_pending_requests(approval_store=store) == []


def test_human_approval_is_audited_and_failure_keeps_request_pending(
    gov_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = gov_env["workspace"]
    store = gov_env["store"]
    audit = gov_env["audit"]
    events = gov_env["events"]
    monkeypatch.setattr(gate, "DEFAULT_AUDIT_LOGGER", None)

    pending = gate.run_tool(
        "coding",
        "delete_file",
        {"path": "src/calc.py"},
        approval_store=store,
        audit_logger=audit,
    )
    req_id = pending["request_id"]

    # Missing audit logger keeps request pending
    with pytest.raises(gate.AuditLogError):
        gate.approve_request(req_id, approver="huzaifa", approval_store=store)
    assert store.get_request(req_id)["status"] == "pending"

    # Failing audit logger keeps request pending
    def failing_audit(event: dict[str, Any]) -> None:
        raise OSError("DB unavailable")

    with pytest.raises(gate.AuditLogError):
        gate.approve_request(
            req_id,
            approver="huzaifa",
            approval_store=store,
            audit_logger=failing_audit,
        )
    assert store.get_request(req_id)["status"] == "pending"
    assert len(gate.list_pending_requests(approval_store=store)) == 1

    # Delete still cannot execute while pending
    still_blocked = gate.run_tool(
        "coding",
        "delete_file",
        {"path": "src/calc.py"},
        approval_store=store,
        audit_logger=audit,
    )
    assert still_blocked["ok"] is False
    assert still_blocked["decision"] == "pending_approval"
    assert (ws / "src" / "calc.py").exists()

    # Working audit logger records the human approval event
    approved = gate.approve_request(
        req_id, approver="huzaifa", approval_store=store, audit_logger=audit
    )
    assert approved.status == "approved"
    assert events[-1]["decision"] == "approved"
    assert events[-1]["risk"] == "high"
    assert events[-1]["agent"] == "coding"
    assert events[-1]["tool"] == "delete_file"


def test_prefix_src_slash_allows_list_files_on_src_itself(
    gov_env: dict[str, Any], tmp_path: Path
) -> None:
    ws = gov_env["workspace"]
    (ws / "src" / "sub").mkdir()
    (ws / "src" / "sub" / "nested.py").write_text("y = 2\n", encoding="utf-8")
    (ws / "src_evil").mkdir()
    (ws / "src_evil" / "secret.py").write_text("z = 3\n", encoding="utf-8")

    # Policy where coding's list_files is scoped strictly to ["src/"]
    scoped_policy = tmp_path / "scoped_policies.yaml"
    policy_text = gate.POLICY_PATH.read_text(encoding="utf-8")
    scoped_text = policy_text.replace(
        "  coding:\n    permissions:\n      read_file:\n        allowed_prefixes:\n          - \"*\"\n      list_files:\n        allowed_prefixes:\n          - \"*\"",
        "  coding:\n    permissions:\n      read_file:\n        allowed_prefixes:\n          - \"*\"\n      list_files:\n        allowed_prefixes:\n          - \"src/\"",
    )
    assert scoped_text != policy_text
    scoped_policy.write_text(scoped_text, encoding="utf-8")

    store = gov_env["store"]
    audit = gov_env["audit"]

    for target_dir in ("src", "src/", "src/sub"):
        res = gate.run_tool(
            "coding",
            "list_files",
            {"path": target_dir},
            approval_store=store,
            audit_logger=audit,
            policy_path=scoped_policy,
        )
        assert res["ok"] is True, f"Expected list_files({target_dir!r}) allowed: {res}"

    res_src = gate.run_tool(
        "coding",
        "list_files",
        {"path": "src"},
        approval_store=store,
        audit_logger=audit,
        policy_path=scoped_policy,
    )
    assert res_src["result"]["files"] == ["src/calc.py", "src/sub/nested.py"]

    for denied_dir in (".", "tests", "src_evil"):
        res_bad = gate.run_tool(
            "coding",
            "list_files",
            {"path": denied_dir},
            approval_store=store,
            audit_logger=audit,
            policy_path=scoped_policy,
        )
        assert res_bad["ok"] is False
        assert res_bad["decision"] == "denied"

    # Non-list_files ("write_file") must still reject writing to "src" itself
    res_write = gate.run_tool(
        "coding",
        "write_file",
        {"path": "src", "content": "x"},
        approval_store=store,
        audit_logger=audit,
        policy_path=scoped_policy,
    )
    assert res_write["ok"] is False
    assert res_write["decision"] == "denied"
