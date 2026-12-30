"""Governance gate: default-deny RBAC, path checks, HITL approvals, and audit hook."""
from __future__ import annotations

import copy
import hashlib
import json
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

from tools import files, sandbox

POLICY_PATH = Path(__file__).resolve().parent / "policies.yaml"

AuditCallback = Callable[[dict[str, Any]], None]
ToolExecutor = Callable[[dict[str, Any]], dict[str, Any]]

_VALID_RISKS = {"low", "medium", "high"}
_AGENT_IDENTITIES = {"manager", "research", "coding", "testing", "verification", "agent", "system"}
_PATH_TOOLS = {"read_file", "list_files", "write_file", "delete_file"}

_TOOL_EXECUTION_MAP: dict[str, ToolExecutor] = {
    "read_file": lambda a: files.read_file(a["path"]),
    "list_files": lambda a: files.list_files(a["path"]),
    "write_file": lambda a: files.write_file(a["path"], a["content"]),
    "delete_file": lambda a: files.delete_file(a["path"]),
    "run_tests": lambda a: sandbox.run_tests(timeout=a["timeout"]),
}

DEFAULT_AUDIT_LOGGER: AuditCallback | None = None


class PolicyError(RuntimeError):
    """Raised when policies.yaml is missing or fails strict validation."""


class AuditLogError(RuntimeError):
    """Raised when audit logging fails (fail-closed)."""


@dataclass
class ApprovalRequest:
    request_id: str
    agent: str
    tool: str
    args: dict[str, Any]
    request_hash: str
    status: str  # "pending" | "approved" | "rejected" | "consumed"
    created_at: str
    decided_by: str | None = None
    decided_at: str | None = None
    consumed_at: str | None = None
    decision_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "agent": self.agent,
            "tool": self.tool,
            "args": copy.deepcopy(self.args),
            "request_hash": self.request_hash,
            "status": self.status,
            "created_at": self.created_at,
            "decided_by": self.decided_by,
            "decided_at": self.decided_at,
            "consumed_at": self.consumed_at,
            "decision_reason": self.decision_reason,
        }


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_request(agent: str, tool: str, canonical_args: dict[str, Any]) -> str:
    payload = json.dumps(
        {"agent": agent, "tool": tool, "args": canonical_args},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_human_approver(approver: str) -> str:
    if not isinstance(approver, str) or not approver.strip():
        raise ValueError("approver must be a non-empty human identifier.")
    cleaned = approver.strip()
    if cleaned.lower() in _AGENT_IDENTITIES:
        raise PermissionError("Agents cannot approve or reject governance requests.")
    return cleaned


class ApprovalStore:
    """In-memory single-use exact-request store for human approvals."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: dict[str, ApprovalRequest] = {}

    def get_or_create_pending(
        self,
        agent: str,
        tool: str,
        canonical_args: dict[str, Any],
        audit_fn: Callable[[ApprovalRequest], None],
    ) -> ApprovalRequest:
        req_hash = _hash_request(agent, tool, canonical_args)
        with self._lock:
            for existing in self._requests.values():
                if existing.request_hash == req_hash and existing.status == "pending":
                    audit_fn(copy.deepcopy(existing))
                    return copy.deepcopy(existing)

            req = ApprovalRequest(
                request_id=uuid.uuid4().hex[:12],
                agent=agent,
                tool=tool,
                args=copy.deepcopy(canonical_args),
                request_hash=req_hash,
                status="pending",
                created_at=_now_iso(),
            )
            audit_fn(copy.deepcopy(req))
            self._requests[req.request_id] = req
            return copy.deepcopy(req)

    def _decide_pending(
        self,
        request_id: str,
        *,
        target_status: str,
        approver: str,
        reason: str | None,
        audit_fn: Callable[[ApprovalRequest], None],
    ) -> ApprovalRequest:
        human = _validate_human_approver(approver)
        with self._lock:
            req = self._requests.get(request_id)
            if req is None:
                raise KeyError(f"Unknown approval request: {request_id}")
            if req.status != "pending":
                raise ValueError(
                    f"Request {request_id} cannot transition to '{target_status}' from status '{req.status}'."
                )
            preview = copy.deepcopy(req)
            preview.status = target_status
            preview.decided_by = human
            preview.decided_at = _now_iso()
            preview.decision_reason = reason
            audit_fn(preview)

            req.status = preview.status
            req.decided_by = preview.decided_by
            req.decided_at = preview.decided_at
            req.decision_reason = preview.decision_reason
            return copy.deepcopy(req)

    def approve(
        self,
        request_id: str,
        *,
        approver: str,
        reason: str = "Approved by human.",
        audit_fn: Callable[[ApprovalRequest], None],
    ) -> ApprovalRequest:
        return self._decide_pending(
            request_id,
            target_status="approved",
            approver=approver,
            reason=reason,
            audit_fn=audit_fn,
        )

    def reject(
        self,
        request_id: str,
        *,
        approver: str,
        reason: str = "Rejected by human.",
        audit_fn: Callable[[ApprovalRequest], None],
    ) -> ApprovalRequest:
        return self._decide_pending(
            request_id,
            target_status="rejected",
            approver=approver,
            reason=reason,
            audit_fn=audit_fn,
        )

    def consume_if_approved(
        self,
        agent: str,
        tool: str,
        canonical_args: dict[str, Any],
        pre_consume_audit_fn: Callable[[ApprovalRequest], None],
    ) -> ApprovalRequest | None:
        req_hash = _hash_request(agent, tool, canonical_args)
        with self._lock:
            for req in self._requests.values():
                if req.request_hash == req_hash and req.status == "approved":
                    pre_consume_audit_fn(copy.deepcopy(req))
                    req.status = "consumed"
                    req.consumed_at = _now_iso()
                    return copy.deepcopy(req)
            return None

    def get_request(self, request_id: str) -> dict[str, Any]:
        with self._lock:
            req = self._requests.get(request_id)
            if req is None:
                raise KeyError(f"Unknown approval request: {request_id}")
            return req.to_dict()

    def list_pending(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                req.to_dict()
                for req in self._requests.values()
                if req.status == "pending"
            ]


DEFAULT_APPROVAL_STORE = ApprovalStore()


def _audit_human_decision(
    logger: AuditCallback | None,
    req: ApprovalRequest,
    *,
    decision: str,
    reason: str,
) -> None:
    _emit_audit(
        logger,
        agent=req.agent,
        tool=req.tool,
        action=_summarize_action(req.tool, req.args),
        risk="high",
        decision=decision,
        reason=f"{reason} (by {req.decided_by}, request_id={req.request_id})",
    )


def approve_request(
    request_id: str,
    *,
    approver: str,
    reason: str = "Approved by human.",
    approval_store: ApprovalStore | None = None,
    audit_logger: AuditCallback | None = None,
) -> ApprovalRequest:
    """Human-only approval entrypoint that fails closed if audit logging fails."""
    store = approval_store or DEFAULT_APPROVAL_STORE
    logger = audit_logger if audit_logger is not None else DEFAULT_AUDIT_LOGGER
    return store.approve(
        request_id,
        approver=approver,
        reason=reason,
        audit_fn=lambda req: _audit_human_decision(
            logger, req, decision="approved", reason=reason
        ),
    )


def reject_request(
    request_id: str,
    *,
    approver: str,
    reason: str = "Rejected by human.",
    approval_store: ApprovalStore | None = None,
    audit_logger: AuditCallback | None = None,
) -> ApprovalRequest:
    """Human-only rejection entrypoint that logs the rejected action."""
    store = approval_store or DEFAULT_APPROVAL_STORE
    logger = audit_logger if audit_logger is not None else DEFAULT_AUDIT_LOGGER
    return store.reject(
        request_id,
        approver=approver,
        reason=reason,
        audit_fn=lambda req: _audit_human_decision(
            logger, req, decision="rejected", reason=reason
        ),
    )


def list_pending_requests(
    approval_store: ApprovalStore | None = None,
) -> list[dict[str, Any]]:
    """Return pending approval requests for human review."""
    store = approval_store or DEFAULT_APPROVAL_STORE
    return store.list_pending()


def _load_policy(policy_path: Path | None = None) -> dict[str, Any]:
    path = policy_path or POLICY_PATH
    if not path.is_file():
        raise PolicyError(f"Policy file missing: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
        policy = yaml.safe_load(raw_text)
    except Exception as exc:
        raise PolicyError(f"Invalid policy YAML: {exc}") from exc

    if not isinstance(policy, dict):
        raise PolicyError("Policy root must be a mapping.")
    if policy.get("default_decision") != "deny":
        raise PolicyError("Policy must explicitly enforce default_decision: deny.")

    blocked = policy.get("blocked_paths")
    if not isinstance(blocked, dict):
        raise PolicyError("Policy blocked_paths must be a mapping.")
    if blocked.get("block_traversal") is not True or blocked.get("workspace_only") is not True:
        raise PolicyError("Policy must require block_traversal and workspace_only.")
    patterns = blocked.get("patterns")
    if not isinstance(patterns, list) or ".env" not in patterns:
        raise PolicyError("Policy blocked_paths.patterns must include '.env'.")

    risk_levels = policy.get("risk_levels")
    if not isinstance(risk_levels, dict) or not _VALID_RISKS.issubset(risk_levels.keys()):
        raise PolicyError("Policy risk_levels must define low, medium, and high.")
    for level in _VALID_RISKS:
        cfg = risk_levels[level]
        if not isinstance(cfg, dict) or not isinstance(cfg.get("requires_approval"), bool):
            raise PolicyError(f"Risk level '{level}' must define boolean requires_approval.")
    if risk_levels["high"]["requires_approval"] is not True:
        raise PolicyError("High-risk actions must require human approval.")

    tools = policy.get("tools")
    if not isinstance(tools, dict) or not tools:
        raise PolicyError("Policy tools must be a non-empty mapping.")
    for tool_name, tool_cfg in tools.items():
        if not isinstance(tool_name, str) or not isinstance(tool_cfg, dict):
            raise PolicyError("Each tool policy entry must be a mapping.")
        if tool_cfg.get("risk") not in _VALID_RISKS:
            raise PolicyError(f"Tool '{tool_name}' has invalid risk level.")

    agents = policy.get("agents")
    if not isinstance(agents, dict) or not agents:
        raise PolicyError("Policy agents must be a non-empty mapping.")
    for agent_name, agent_cfg in agents.items():
        if not isinstance(agent_name, str) or not isinstance(agent_cfg, dict):
            raise PolicyError("Each agent policy entry must be a mapping.")
        perms = agent_cfg.get("permissions")
        if not isinstance(perms, dict):
            raise PolicyError(f"Agent '{agent_name}' permissions must be a mapping.")
        for perm_tool, perm_cfg in perms.items():
            if perm_tool not in tools:
                raise PolicyError(
                    f"Agent '{agent_name}' references unknown tool '{perm_tool}'."
                )
            if not isinstance(perm_cfg, dict):
                raise PolicyError(
                    f"Permission '{agent_name}.{perm_tool}' must be a mapping."
                )
            prefixes = perm_cfg.get("allowed_prefixes")
            if not isinstance(prefixes, list) or not all(
                isinstance(p, str) for p in prefixes
            ):
                raise PolicyError(
                    f"Permission '{agent_name}.{perm_tool}.allowed_prefixes' must be a list of strings."
                )

    return policy


def _validate_and_canonicalize_args(
    tool: str, raw_args: dict[str, Any] | None
) -> dict[str, Any]:
    if raw_args is None:
        args: dict[str, Any] = {}
    elif isinstance(raw_args, dict):
        args = dict(raw_args)
    else:
        raise ValueError("Tool args must be a dict or None.")

    if tool == "read_file" or tool == "delete_file":
        if set(args.keys()) != {"path"}:
            raise ValueError(f"{tool} requires exact keys {{'path'}}.")
        return {"path": _validate_tool_path(args["path"], allow_root=False)}

    if tool == "list_files":
        if not set(args.keys()).issubset({"path"}):
            raise ValueError("list_files allows only optional 'path' key.")
        path_val = args.get("path", ".")
        return {"path": _validate_tool_path(path_val, allow_root=True)}

    if tool == "write_file":
        if set(args.keys()) != {"path", "content"}:
            raise ValueError("write_file requires exact keys {'path', 'content'}.")
        if not isinstance(args["content"], str):
            raise ValueError("write_file 'content' must be a string.")
        return {
            "path": _validate_tool_path(args["path"], allow_root=False),
            "content": args["content"],
        }

    if tool == "run_tests":
        if not set(args.keys()).issubset({"timeout"}):
            raise ValueError("run_tests allows only optional 'timeout' key.")
        timeout = args.get("timeout", 60)
        if isinstance(timeout, bool) or not isinstance(timeout, int) or not (1 <= timeout <= 300):
            raise ValueError("run_tests 'timeout' must be an int between 1 and 300.")
        return {"timeout": timeout}

    raise PermissionError(f"Unknown tool: {tool}")


def _validate_tool_path(rel_path: Any, *, allow_root: bool) -> str:
    workspace_root, target = files._resolve_workspace_path(rel_path, allow_root=allow_root)
    return target.relative_to(workspace_root).as_posix()


def _path_matches_prefixes(
    rel_posix: str,
    allowed_prefixes: list[str],
    *,
    allow_dir_exact: bool = False,
) -> bool:
    for prefix in allowed_prefixes:
        if prefix == "*":
            return True
        base = prefix.rstrip("/")
        if not base:
            continue
        if rel_posix.startswith(f"{base}/"):
            return True
        if (allow_dir_exact or not prefix.endswith("/")) and rel_posix == base:
            return True
    return False


def _summarize_action(tool: str, args: dict[str, Any] | None) -> str:
    if not isinstance(args, dict):
        return tool
    if tool in _PATH_TOOLS and "path" in args:
        return f"{tool}:{args['path']}"
    if tool == "run_tests":
        return f"run_tests:timeout={args.get('timeout', 60)}"
    return tool


def _emit_audit(
    audit_logger: AuditCallback | None,
    *,
    agent: str,
    tool: str,
    action: str,
    risk: str,
    decision: str,
    reason: str,
) -> None:
    if audit_logger is None or not callable(audit_logger):
        raise AuditLogError("Audit logging failed: no audit logger configured.")
    event = {
        "agent": agent,
        "action": action,
        "tool": tool,
        "risk": risk,
        "decision": decision,
        "reason": reason,
        "timestamp": _now_iso(),
    }
    try:
        audit_logger(event)
    except Exception as exc:
        raise AuditLogError(f"Audit logging failed: {exc}") from exc


def _denied_result(
    *,
    agent: str,
    tool: str,
    risk: str,
    reason: str,
) -> dict[str, Any]:
    return {
        "ok": False,
        "decision": "denied",
        "risk": risk,
        "agent": agent,
        "tool": tool,
        "result": None,
        "reason": reason,
    }


def _deny(
    audit_logger: AuditCallback | None,
    *,
    agent: str,
    tool: str,
    action: str,
    risk: str,
    reason: str,
) -> dict[str, Any]:
    try:
        _emit_audit(
            audit_logger,
            agent=agent,
            tool=tool,
            action=action,
            risk=risk,
            decision="denied",
            reason=reason,
        )
    except AuditLogError as exc:
        return _denied_result(agent=agent, tool=tool, risk=risk, reason=str(exc))
    return _denied_result(agent=agent, tool=tool, risk=risk, reason=reason)


def run_tool(
    agent: str,
    tool: str,
    args: dict[str, Any] | None = None,
    *,
    approval_store: ApprovalStore | None = None,
    audit_logger: AuditCallback | None = None,
    policy_path: Path | None = None,
) -> dict[str, Any]:
    """Single governance-enforced entrypoint for every agent tool call."""
    logger = audit_logger if audit_logger is not None else DEFAULT_AUDIT_LOGGER
    store = approval_store or DEFAULT_APPROVAL_STORE
    safe_agent = agent if isinstance(agent, str) and agent else "<invalid>"
    safe_tool = tool if isinstance(tool, str) and tool else "<invalid>"
    raw_action = _summarize_action(safe_tool, args)

    if not isinstance(agent, str) or not agent.strip() or not isinstance(tool, str) or not tool.strip():
        return _deny(
            logger,
            agent=safe_agent,
            tool=safe_tool,
            action=raw_action,
            risk="unknown",
            reason="Agent and tool must be non-empty strings.",
        )

    try:
        policy = _load_policy(policy_path)
    except PolicyError as exc:
        return _deny(
            logger,
            agent=agent,
            tool=tool,
            action=raw_action,
            risk="unknown",
            reason=str(exc),
        )

    tool_cfg = policy["tools"].get(tool)
    if tool_cfg is None or tool not in _TOOL_EXECUTION_MAP:
        return _deny(
            logger,
            agent=agent,
            tool=tool,
            action=raw_action,
            risk="unknown",
            reason=f"Unknown or unpermitted tool '{tool}' (default deny).",
        )

    risk = tool_cfg["risk"]
    agent_cfg = policy["agents"].get(agent)
    if agent_cfg is None:
        return _deny(
            logger,
            agent=agent,
            tool=tool,
            action=raw_action,
            risk=risk,
            reason=f"Unknown agent '{agent}' (default deny).",
        )

    perm_cfg = agent_cfg["permissions"].get(tool)
    if perm_cfg is None:
        return _deny(
            logger,
            agent=agent,
            tool=tool,
            action=raw_action,
            risk=risk,
            reason=f"Agent '{agent}' is not allowed to call '{tool}'.",
        )

    try:
        canonical_args = _validate_and_canonicalize_args(tool, args)
    except (PermissionError, ValueError) as exc:
        return _deny(
            logger,
            agent=agent,
            tool=tool,
            action=raw_action,
            risk=risk,
            reason=str(exc),
        )

    action_summary = _summarize_action(tool, canonical_args)
    if tool in _PATH_TOOLS:
        if not _path_matches_prefixes(
            canonical_args["path"],
            perm_cfg["allowed_prefixes"],
            allow_dir_exact=(tool == "list_files"),
        ):
            return _deny(
                logger,
                agent=agent,
                tool=tool,
                action=action_summary,
                risk=risk,
                reason=f"Agent '{agent}' cannot access path '{canonical_args['path']}' with '{tool}'.",
            )

    requires_approval = policy["risk_levels"][risk]["requires_approval"]
    if requires_approval:
        try:
            consumed_req = store.consume_if_approved(
                agent,
                tool,
                canonical_args,
                lambda req: _emit_audit(
                    logger,
                    agent=agent,
                    tool=tool,
                    action=action_summary,
                    risk=risk,
                    decision="allowed",
                    reason=f"Human approval {req.request_id} by {req.decided_by} consumed.",
                ),
            )
        except AuditLogError as exc:
            return _denied_result(agent=agent, tool=tool, risk=risk, reason=str(exc))

        if consumed_req is None:
            try:
                pending = store.get_or_create_pending(
                    agent,
                    tool,
                    canonical_args,
                    lambda req: _emit_audit(
                        logger,
                        agent=agent,
                        tool=tool,
                        action=action_summary,
                        risk=risk,
                        decision="pending_approval",
                        reason=f"Human approval required (request_id={req.request_id}).",
                    ),
                )
            except AuditLogError as exc:
                return _denied_result(agent=agent, tool=tool, risk=risk, reason=str(exc))
            return {
                "ok": False,
                "decision": "pending_approval",
                "risk": risk,
                "request_id": pending.request_id,
                "agent": agent,
                "tool": tool,
                "result": None,
                "reason": f"Human approval required for high-risk tool '{tool}'.",
            }
    else:
        try:
            _emit_audit(
                logger,
                agent=agent,
                tool=tool,
                action=action_summary,
                risk=risk,
                decision="allowed",
                reason="Allowed by policy.",
            )
        except AuditLogError as exc:
            return _denied_result(agent=agent, tool=tool, risk=risk, reason=str(exc))

    try:
        result = _TOOL_EXECUTION_MAP[tool](canonical_args)
    except Exception as exc:
        return {
            "ok": False,
            "decision": "allowed",
            "risk": risk,
            "agent": agent,
            "tool": tool,
            "result": None,
            "error": str(exc),
            "reason": "Allowed by policy, but tool execution failed.",
        }

    return {
        "ok": True,
        "decision": "allowed",
        "risk": risk,
        "agent": agent,
        "tool": tool,
        "result": result,
        "reason": "Allowed by policy.",
    }
