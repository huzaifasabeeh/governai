"""Shared workspace context and gated action execution for agents."""
from __future__ import annotations

from typing import Any

from governance import gate


def gather_workspace_context(
    agent_name: str,
    *,
    max_files: int = 12,
    max_chars_per_file: int = 4000,
) -> dict[str, Any]:
    """List and read workspace files strictly through gate.run_tool."""
    list_res = gate.run_tool(agent_name, "list_files", {"path": "."})
    if not list_res["ok"]:
        return {
            "status": list_res["decision"],
            "reason": list_res.get("reason", "Failed to list workspace files."),
            "request_id": list_res.get("request_id"),
            "files": [],
            "contents": {},
        }

    file_list: list[str] = list(list_res["result"].get("files", []))
    contents: dict[str, str] = {}
    for rel_path in file_list[:max_files]:
        read_res = gate.run_tool(agent_name, "read_file", {"path": rel_path})
        if read_res["decision"] in ("denied", "pending_approval"):
            return {
                "status": read_res["decision"],
                "reason": read_res.get("reason", "Read blocked by governance."),
                "request_id": read_res.get("request_id"),
                "files": file_list,
                "contents": contents,
            }
        if read_res["ok"] and read_res.get("result") is not None:
            text = str(read_res["result"].get("content", ""))
            contents[rel_path] = text[:max_chars_per_file]

    return {
        "status": "ok",
        "files": file_list,
        "contents": contents,
    }


def format_context_prompt(context: dict[str, Any]) -> str:
    """Format workspace listing and file contents for an agent prompt."""
    lines = ["Workspace files:"]
    files = context.get("files", [])
    if not files:
        lines.append("(none)")
    else:
        for path in files:
            lines.append(f"- {path}")

    contents = context.get("contents", {})
    if contents:
        lines.append("\nFile contents:")
        for path, text in contents.items():
            lines.append(f"--- {path} ---\n{text}")
    return "\n".join(lines)


def execute_gated_actions(
    agent_name: str,
    actions: list[Any],
    action_builder: Any,
    *,
    skip_tools: frozenset[str] = frozenset(),
) -> tuple[str, dict[str, Any] | None, list[dict[str, Any]]]:
    """Execute proposed actions via gate.run_tool, stopping on deny or pending_approval."""
    action_results: list[dict[str, Any]] = []
    for action in actions:
        tool_name, tool_args = action_builder(action)
        if tool_name in skip_tools:
            continue
        res = gate.run_tool(agent_name, tool_name, tool_args)
        action_results.append(res)
        if res["decision"] in ("denied", "pending_approval"):
            return res["decision"], res, action_results
    return "completed", None, action_results
