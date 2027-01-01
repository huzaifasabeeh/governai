"""Testing agent: writes tests in tests/ and runs Docker pytest strictly via gate."""
from __future__ import annotations

from typing import Any

from agents.common import (
    execute_gated_actions,
    format_context_prompt,
    gather_workspace_context,
)
from agents.llm import (
    AgentPlan,
    LLMBudget,
    LLMBudgetExceeded,
    action_to_tool_args,
    invoke_structured,
)
from governance import gate

AGENT_NAME = "testing"

_SYSTEM_PROMPT = (
    "You are the Testing agent in GovernAI-SE. "
    "You can read files in workspace/, and write pytest files ONLY inside tests/. "
    "Do NOT write inside src/ and do NOT delete files. "
    "Use imports relative to workspace/src (for example `from calc import add` because PYTHONPATH=/workspace/src)."
)


def _error_result(
    status: str,
    *,
    reason: str,
    summary: str = "",
    request_id: str | None = None,
    actions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "agent": AGENT_NAME,
        "passed": False,
        "exit_code": None,
        "output": "",
        "summary": summary,
        "reason": reason,
        "request_id": request_id,
        "actions": actions or [],
    }


def run_testing_step(
    task: str,
    *,
    llm: Any,
    budget: LLMBudget,
    feedback: str | None = None,
) -> dict[str, Any]:
    """Run one Testing agent step and verify pass/fail strictly from run_tests exit code."""
    context = gather_workspace_context(AGENT_NAME)
    if context["status"] != "ok":
        return _error_result(
            context["status"],
            reason=context.get("reason", "Workspace context blocked."),
            request_id=context.get("request_id"),
        )

    user_parts = [f"Task:\n{task}", format_context_prompt(context)]
    if feedback:
        user_parts.append(f"Previous test output:\n{feedback}")
    user_parts.append(
        "Create or update pytest tests under tests/ to thoroughly verify the task."
    )

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]

    try:
        plan = invoke_structured(llm, AgentPlan, messages, budget)
    except LLMBudgetExceeded as exc:
        return _error_result("budget_exceeded", reason=str(exc))
    except Exception as exc:
        return _error_result(
            "error", reason=f"Testing LLM error ({type(exc).__name__}): {exc}"
        )

    # Defer run_tests to the deterministic call below so tests run once after writes.
    status, blocked_res, action_results = execute_gated_actions(
        AGENT_NAME,
        plan.actions,
        action_to_tool_args,
        skip_tools=frozenset({"run_tests"}),
    )
    if blocked_res is not None:
        return _error_result(
            status,
            reason=blocked_res.get("reason", "Action blocked by governance."),
            summary=plan.summary,
            request_id=blocked_res.get("request_id"),
            actions=action_results,
        )

    run_res = gate.run_tool(AGENT_NAME, "run_tests", {})
    action_results.append(run_res)

    if run_res["decision"] in ("denied", "pending_approval"):
        return _error_result(
            run_res["decision"],
            reason=run_res.get("reason", "run_tests blocked by governance."),
            summary=plan.summary,
            request_id=run_res.get("request_id"),
            actions=action_results,
        )

    tool_result = run_res.get("result") or {}
    exit_code = tool_result.get("exit_code")
    output = str(tool_result.get("output") or run_res.get("error") or "")
    passed = bool(run_res.get("ok") and exit_code == 0)

    return {
        "status": "passed" if passed else "failed",
        "agent": AGENT_NAME,
        "passed": passed,
        "exit_code": exit_code,
        "output": output,
        "summary": plan.summary,
        "actions": action_results,
    }
