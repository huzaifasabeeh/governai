"""Coding agent: reads workspace files and writes/deletes strictly in src/ via gate."""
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

AGENT_NAME = "coding"

_SYSTEM_PROMPT = (
    "You are the Coding agent in GovernAI-SE. "
    "You can read files in workspace/, and write or delete files ONLY inside src/. "
    "You must never access .env or paths outside workspace/, and you cannot run tests. "
    "Return clean, complete Python code in write_file actions for src/."
)


def run_coding_step(
    task: str,
    *,
    llm: Any,
    budget: LLMBudget,
    feedback: str | None = None,
) -> dict[str, Any]:
    """Run one Coding agent step, routing every tool call through gate.run_tool."""
    context = gather_workspace_context(AGENT_NAME)
    if context["status"] != "ok":
        return {
            "status": context["status"],
            "agent": AGENT_NAME,
            "summary": "",
            "reason": context.get("reason", "Workspace context blocked."),
            "request_id": context.get("request_id"),
            "actions": [],
        }

    user_parts = [f"Task:\n{task}", format_context_prompt(context)]
    if feedback:
        user_parts.append(
            f"Previous test run failed with output:\n{feedback}\nFix the implementation under src/."
        )

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]

    try:
        plan = invoke_structured(llm, AgentPlan, messages, budget)
    except LLMBudgetExceeded as exc:
        return {
            "status": "budget_exceeded",
            "agent": AGENT_NAME,
            "summary": "",
            "reason": str(exc),
            "actions": [],
        }
    except Exception as exc:
        return {
            "status": "error",
            "agent": AGENT_NAME,
            "summary": "",
            "reason": f"Coding LLM error ({type(exc).__name__}): {exc}",
            "actions": [],
        }

    status, blocked_res, action_results = execute_gated_actions(
        AGENT_NAME, plan.actions, action_to_tool_args
    )
    if blocked_res is not None:
        return {
            "status": status,
            "agent": AGENT_NAME,
            "summary": plan.summary,
            "reason": blocked_res.get("reason", "Action blocked by governance."),
            "request_id": blocked_res.get("request_id"),
            "actions": action_results,
        }

    return {
        "status": "completed",
        "agent": AGENT_NAME,
        "summary": plan.summary,
        "actions": action_results,
    }
