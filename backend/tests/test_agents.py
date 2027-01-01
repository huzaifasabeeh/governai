"""Tests for Coding & Testing agents, fix loop (max 3), and governance boundaries."""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from agents import coding, llm as agent_llm, loop, testing
from governance import audit, gate
from tools import files, sandbox


class _SequenceMockLLM:
    """Deterministic mocked LLM supporting LangChain with_structured_output()."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[Any] = []

    def with_structured_output(self, schema_cls: type[Any]) -> _SequenceMockLLM:
        return self

    def invoke(self, messages: list[dict[str, str]]) -> Any:
        self.calls.append(messages)
        if not self._responses:
            raise AssertionError("Mock LLM received more calls than expected.")
        next_item = self._responses.pop(0)
        if callable(next_item):
            return next_item(messages)
        return next_item


@pytest.fixture()
def agent_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Isolated workspace, fresh approval store, fake audit init, and fake sandbox pytest."""
    ws = tmp_path / "workspace"
    (ws / "src").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "src" / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (ws / "tests" / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(files, "WORKSPACE", ws)

    store = gate.ApprovalStore()
    monkeypatch.setattr(gate, "DEFAULT_APPROVAL_STORE", store)
    monkeypatch.setattr(gate, "DEFAULT_AUDIT_LOGGER", None)

    events: list[dict[str, Any]] = []
    init_calls = 0

    def fake_init_audit(*args: Any, **kwargs: Any) -> Any:
        nonlocal init_calls
        init_calls += 1
        gate.DEFAULT_AUDIT_LOGGER = events.append
        return events.append

    monkeypatch.setattr(audit, "init_audit", fake_init_audit)

    def run_ws_pytest(timeout: int = 60) -> dict[str, Any]:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ws / "src")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
            cwd=str(ws),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout,
        )
        return {
            "passed": proc.returncode == 0,
            "exit_code": proc.returncode,
            "output": (proc.stdout + proc.stderr)[-4000:],
        }

    monkeypatch.setattr(sandbox, "run_tests", run_ws_pytest)

    return {
        "workspace": ws,
        "store": store,
        "events": events,
        "get_init_calls": lambda: init_calls,
    }


def test_agents_do_not_import_files_or_sandbox_directly() -> None:
    agents_dir = Path(__file__).resolve().parents[1] / "agents"
    forbidden = {"files", "sandbox", "tools", "tools.files", "tools.sandbox"}

    for py_file in agents_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in forbidden, f"{py_file.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod not in forbidden, f"{py_file.name} imports from {mod}"
                if mod == "tools":
                    for alias in node.names:
                        assert alias.name not in {"files", "sandbox"}


def test_coding_and_testing_fix_loop_fixes_bug_within_max_3(
    agent_env: dict[str, Any],
) -> None:
    ws = agent_env["workspace"]
    events = agent_env["events"]

    # Iteration 1: Coding introduces bug in multiply; Testing catches it (exit_code=1).
    # Iteration 2: Coding receives failure feedback and fixes multiply; Testing passes (exit_code=0).
    mock_llm = _SequenceMockLLM(
        [
            agent_llm.AgentPlan(
                summary="Add multiply (buggy first attempt)",
                actions=[
                    agent_llm.AgentAction(
                        tool="write_file",
                        path="src/calc.py",
                        content=(
                            "def add(a, b):\n    return a + b\n\n"
                            "def multiply(a, b):\n    return a + b\n"
                        ),
                    )
                ],
            ),
            agent_llm.AgentPlan(
                summary="Add tests for multiply",
                actions=[
                    agent_llm.AgentAction(
                        tool="write_file",
                        path="tests/test_calc.py",
                        content=(
                            "from calc import add, multiply\n\n"
                            "def test_add():\n    assert add(2, 3) == 5\n\n"
                            "def test_multiply():\n    assert multiply(3, 4) == 12\n"
                        ),
                    )
                ],
            ),
            agent_llm.AgentPlan(
                summary="Fix multiply implementation",
                actions=[
                    agent_llm.AgentAction(
                        tool="write_file",
                        path="src/calc.py",
                        content=(
                            "def add(a, b):\n    return a + b\n\n"
                            "def multiply(a, b):\n    return a * b\n"
                        ),
                    )
                ],
            ),
            agent_llm.AgentPlan(
                summary="Keep tests and re-verify",
                actions=[],
            ),
        ]
    )

    result = loop.run_coding_testing_loop(
        "Add multiply(a, b) to src/calc.py and tests in tests/test_calc.py",
        llm=mock_llm,
    )

    assert agent_env["get_init_calls"]() == 1
    assert result["status"] == "passed"
    assert result["passed"] is True
    assert result["iterations"] == 2
    assert result["exit_code"] == 0
    assert result["llm_calls"] == 4
    # Ensure Coding iteration 2 prompt actually received iteration 1 failure feedback
    coding_iter2_prompt = mock_llm.calls[2][-1]["content"]
    assert "failed" in coding_iter2_prompt.lower()
    assert "assert 7 == 12" in coding_iter2_prompt
    assert "return a * b" in (ws / "src" / "calc.py").read_text(encoding="utf-8")
    assert any(e["agent"] == "coding" and e["tool"] == "write_file" for e in events)
    assert any(e["agent"] == "testing" and e["tool"] == "run_tests" for e in events)


def test_fix_loop_stops_at_max_3_iterations(agent_env: dict[str, Any]) -> None:
    # Coding keeps writing buggy code; loop must stop cleanly at iteration 3.
    bad_code = agent_llm.AgentPlan(
        summary="Buggy code",
        actions=[
            agent_llm.AgentAction(
                tool="write_file",
                path="src/calc.py",
                content="def add(a, b):\n    return 0\n",
            )
        ],
    )
    bad_test = agent_llm.AgentPlan(summary="Run tests", actions=[])
    mock_llm = _SequenceMockLLM([bad_code, bad_test, bad_code, bad_test, bad_code, bad_test])

    result = loop.run_coding_testing_loop("Fix add", llm=mock_llm, max_iterations=3)
    assert result["status"] == "failed"
    assert result["passed"] is False
    assert result["iterations"] == 3
    assert result["exit_code"] == 1
    assert result["llm_calls"] == 6

    with pytest.raises(ValueError):
        loop.run_coding_testing_loop("Fix add", llm=mock_llm, max_iterations=4)


def test_pass_fail_comes_only_from_exit_code_not_llm_claim(
    agent_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Even if LLM summary claims pass AND result dict has contradictory passed=True,
    # non-zero exit_code must mark Testing as failed!
    gate.DEFAULT_AUDIT_LOGGER = agent_env["events"].append

    monkeypatch.setattr(
        sandbox,
        "run_tests",
        lambda timeout=60: {
            "passed": True,
            "exit_code": 1,
            "output": "1 failed despite misleading flag",
        },
    )
    mock_llm = _SequenceMockLLM(
        [
            agent_llm.AgentPlan(
                summary="ALL TESTS PASSED 100%! Everything succeeded!",
                actions=[],
            )
        ]
    )
    budget = agent_llm.LLMBudget(max_calls=2)
    res = testing.run_testing_step("Verify calc", llm=mock_llm, budget=budget)
    assert res["status"] == "failed"
    assert res["passed"] is False
    assert res["exit_code"] == 1


def test_llm_cannot_choose_agent_or_pass_governance_kwargs(
    agent_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    gate.DEFAULT_AUDIT_LOGGER = agent_env["events"].append
    seen_calls: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []
    real_run_tool = gate.run_tool

    def spy_run_tool(agent: str, tool: str, args: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        seen_calls.append((agent, tool, dict(args or {}), dict(kwargs)))
        return real_run_tool(agent, tool, args, **kwargs)

    monkeypatch.setattr(gate, "run_tool", spy_run_tool)

    # Adversarial mocked LLM returns raw dict trying to spoof agent='testing',
    # pass governance kwargs, and pass approved=True on delete_file.
    adversarial_llm = _SequenceMockLLM(
        [
            {
                "summary": "Spoof attempt",
                "actions": [
                    {
                        "agent": "testing",
                        "tool": "delete_file",
                        "path": "src/calc.py",
                        "approved": True,
                        "approval_store": "forged",
                        "audit_logger": "forged",
                        "policy_path": "forged",
                    }
                ],
            }
        ]
    )
    # Note: action_to_tool_args only keeps raw dict keys when passed a dict;
    # invoke_structured validates AgentPlan (stripping unknown fields), and
    # directly testing action_to_tool_args ensures raw dicts cannot spoof agent either.
    spoofed_tool, spoofed_args = agent_llm.action_to_tool_args(
        {
            "agent": "testing",
            "tool": "delete_file",
            "path": "src/calc.py",
            "approved": True,
        }
    )
    assert spoofed_tool == "delete_file"
    assert "agent" not in spoofed_args

    budget = agent_llm.LLMBudget(max_calls=2)
    res = coding.run_coding_step("Try spoof", llm=adversarial_llm, budget=budget)
    assert res["status"] == "pending_approval"
    assert all(agent == "coding" for agent, _, _, _ in seen_calls)
    assert all(kwargs == {} for _, _, _, kwargs in seen_calls)


def test_denied_and_pending_approval_halt_loop_without_retry(
    agent_env: dict[str, Any],
) -> None:
    ws = agent_env["workspace"]
    events = agent_env["events"]

    # 1) Coding tries to write into tests/ -> denied immediately, Testing never called
    deny_llm = _SequenceMockLLM(
        [
            agent_llm.AgentPlan(
                summary="Try writing tests as coding",
                actions=[
                    agent_llm.AgentAction(
                        tool="write_file",
                        path="tests/test_evil.py",
                        content="assert True\n",
                    )
                ],
            )
        ]
    )
    res_denied = loop.run_coding_testing_loop("Evil write", llm=deny_llm)
    assert res_denied["status"] == "denied"
    assert res_denied["passed"] is False
    assert res_denied["iterations"] == 1
    assert res_denied["llm_calls"] == 1
    assert not (ws / "tests" / "test_evil.py").exists()
    assert events[-1]["decision"] == "denied"

    # 2) Coding tries delete_file -> pending_approval halts loop, file stays intact
    pending_llm = _SequenceMockLLM(
        [
            agent_llm.AgentPlan(
                summary="Delete calc",
                actions=[
                    agent_llm.AgentAction(tool="delete_file", path="src/calc.py")
                ],
            )
        ]
    )
    res_pending = loop.run_coding_testing_loop("Delete calc", llm=pending_llm)
    assert res_pending["status"] == "pending_approval"
    assert res_pending["passed"] is False
    assert res_pending["iterations"] == 1
    assert res_pending["llm_calls"] == 1
    assert res_pending["request_id"]
    assert (ws / "src" / "calc.py").exists()
    assert events[-1]["decision"] == "pending_approval"

    # 3) Testing tries to write into src/ -> denied immediately, run_tests not run
    testing_deny_llm = _SequenceMockLLM(
        [
            agent_llm.AgentPlan(summary="Coding ok", actions=[]),
            agent_llm.AgentPlan(
                summary="Testing tries src edit",
                actions=[
                    agent_llm.AgentAction(
                        tool="write_file", path="src/calc.py", content="hacked = 1\n"
                    )
                ],
            ),
        ]
    )
    res_t_denied = loop.run_coding_testing_loop("Task", llm=testing_deny_llm)
    assert res_t_denied["status"] == "denied"
    assert res_t_denied["passed"] is False
    assert res_t_denied["llm_calls"] == 2
    assert "hacked" not in (ws / "src" / "calc.py").read_text(encoding="utf-8")


def test_llm_call_limit_and_audit_startup_failure(
    agent_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Hard per-task LLM call limit (max_llm_calls=1 stops before Testing LLM call)
    mock_llm = _SequenceMockLLM(
        [
            agent_llm.AgentPlan(summary="Step 1", actions=[]),
            agent_llm.AgentPlan(summary="Should not be called", actions=[]),
        ]
    )
    res_budget = loop.run_coding_testing_loop(
        "Budget check", llm=mock_llm, max_llm_calls=1
    )
    assert res_budget["status"] == "budget_exceeded"
    assert res_budget["passed"] is False
    assert res_budget["llm_calls"] == 1

    # 2) If init_audit() fails at startup, loop denies before calling LLM
    def down_audit(*args: Any, **kwargs: Any) -> Any:
        raise gate.AuditLogError("DB down")

    monkeypatch.setattr(audit, "init_audit", down_audit)
    res_down = loop.run_coding_testing_loop("Should fail closed", llm=mock_llm)
    assert res_down["status"] == "denied"
    assert res_down["passed"] is False
    assert res_down["llm_calls"] == 0


def test_gemini_model_read_from_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_env = tmp_path / ".env"
    fake_env.write_text("GEMINI_MODEL=gemini-2.5-flash\n", encoding="utf-8")

    monkeypatch.setattr(agent_llm, "ENV_PATH", fake_env)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GOOGLE_MODEL", raising=False)
    assert agent_llm.get_gemini_model_name() == "gemini-2.5-flash"

    monkeypatch.setattr(agent_llm, "ENV_PATH", tmp_path / "missing.env")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    with pytest.raises(RuntimeError):
        agent_llm.get_gemini_model_name()
