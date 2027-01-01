"""Bounded Coding + Testing fix loop (max 3 iterations) with startup audit init."""
from __future__ import annotations

import argparse
import json
from typing import Any

from agents.coding import run_coding_step
from agents.llm import LLMBudget, build_gemini_llm
from agents.testing import run_testing_step
from governance import audit, gate

MAX_FIX_ITERATIONS = 3
DEFAULT_MAX_LLM_CALLS = 6


def run_coding_testing_loop(
    task: str,
    *,
    llm: Any = None,
    max_iterations: int = MAX_FIX_ITERATIONS,
    max_llm_calls: int = DEFAULT_MAX_LLM_CALLS,
    init_audit_db: bool = True,
) -> dict[str, Any]:
    """Run Coding -> Testing fix loop (max 3), halting on pass, deny, or pending approval."""
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be a non-empty string.")
    if isinstance(max_iterations, bool) or not (1 <= max_iterations <= MAX_FIX_ITERATIONS):
        raise ValueError(f"max_iterations must be between 1 and {MAX_FIX_ITERATIONS}.")

    if init_audit_db:
        try:
            audit.init_audit()
        except gate.AuditLogError as exc:
            return {
                "status": "denied",
                "passed": False,
                "iterations": 0,
                "exit_code": None,
                "output": "",
                "reason": str(exc),
                "llm_calls": 0,
                "history": [],
            }

    active_llm = llm if llm is not None else build_gemini_llm()
    budget = LLMBudget(max_calls=max_llm_calls)

    history: list[dict[str, Any]] = []
    feedback: str | None = None
    last_exit_code: int | None = None
    last_output = ""

    for iteration in range(1, max_iterations + 1):
        coding_res = run_coding_step(
            task, llm=active_llm, budget=budget, feedback=feedback
        )
        entry: dict[str, Any] = {"iteration": iteration, "coding": coding_res}

        if coding_res["status"] != "completed":
            history.append(entry)
            return {
                "status": coding_res["status"],
                "passed": False,
                "iterations": iteration,
                "exit_code": last_exit_code,
                "output": last_output,
                "reason": coding_res.get("reason", ""),
                "request_id": coding_res.get("request_id"),
                "llm_calls": budget.calls_used,
                "history": history,
            }

        testing_res = run_testing_step(
            task, llm=active_llm, budget=budget, feedback=feedback
        )
        entry["testing"] = testing_res
        history.append(entry)

        if testing_res["status"] in (
            "denied",
            "pending_approval",
            "budget_exceeded",
            "error",
        ):
            return {
                "status": testing_res["status"],
                "passed": False,
                "iterations": iteration,
                "exit_code": testing_res.get("exit_code"),
                "output": testing_res.get("output", ""),
                "reason": testing_res.get("reason", ""),
                "request_id": testing_res.get("request_id"),
                "llm_calls": budget.calls_used,
                "history": history,
            }

        last_exit_code = testing_res.get("exit_code")
        last_output = testing_res.get("output", "")

        if testing_res["passed"]:
            return {
                "status": "passed",
                "passed": True,
                "iterations": iteration,
                "exit_code": last_exit_code,
                "output": last_output,
                "llm_calls": budget.calls_used,
                "history": history,
            }

        feedback = last_output or f"Tests exited with code {last_exit_code}."

    return {
        "status": "failed",
        "passed": False,
        "iterations": max_iterations,
        "exit_code": last_exit_code,
        "output": last_output,
        "reason": f"Tests still failing after {max_iterations} iteration(s).",
        "llm_calls": budget.calls_used,
        "history": history,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run GovernAI-SE Coding + Testing fix loop (max 3)."
    )
    parser.add_argument("task", help="Software engineering task description.")
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=MAX_FIX_ITERATIONS,
        help="Max Coding->Testing iterations (1-3).",
    )
    parser.add_argument(
        "--max-llm-calls",
        type=int,
        default=DEFAULT_MAX_LLM_CALLS,
        help="Max total LLM calls for the task.",
    )
    args = parser.parse_args(argv)

    result = run_coding_testing_loop(
        args.task,
        max_iterations=args.max_iterations,
        max_llm_calls=args.max_llm_calls,
        init_audit_db=True,
    )
    summary = {
        "status": result["status"],
        "passed": result["passed"],
        "iterations": result["iterations"],
        "exit_code": result.get("exit_code"),
        "llm_calls": result["llm_calls"],
        "reason": result.get("reason", ""),
        "request_id": result.get("request_id"),
        "output": result.get("output", ""),
    }
    print(json.dumps(summary, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
