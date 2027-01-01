"""Shared Gemini LLM loader, structured schemas, and per-task call budget."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

ENV_PATH = Path(__file__).resolve().parents[1] / ".env"

TModel = TypeVar("TModel", bound=BaseModel)


class LLMBudgetExceeded(RuntimeError):
    """Raised when a task exceeds its maximum allowed LLM calls."""


@dataclass
class LLMBudget:
    """Hard per-task cap on LLM invocations."""

    max_calls: int = 6
    calls_used: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.max_calls, bool) or self.max_calls < 1:
            raise ValueError("max_calls must be a positive integer.")

    def consume(self) -> None:
        if self.calls_used >= self.max_calls:
            raise LLMBudgetExceeded(
                f"LLM call limit reached ({self.calls_used}/{self.max_calls})."
            )
        self.calls_used += 1


class AgentAction(BaseModel):
    """Structured tool request proposed by an LLM agent."""

    tool: str = Field(
        description="Tool name: read_file, list_files, write_file, delete_file, or run_tests."
    )
    path: str = Field(
        default=".",
        description="Workspace-relative file or folder path.",
    )
    content: str = Field(
        default="",
        description="Full UTF-8 file contents when tool is write_file.",
    )
    timeout: int = Field(
        default=60,
        description="Timeout in seconds when tool is run_tests.",
    )


class AgentPlan(BaseModel):
    """Structured plan returned by Coding or Testing agent."""

    summary: str = Field(description="Short summary of the planned changes.")
    actions: list[AgentAction] = Field(default_factory=list)


def get_gemini_model_name() -> str:
    """Read Gemini model name from backend/.env without printing secrets."""
    load_dotenv(ENV_PATH, override=False)
    model_name = (
        os.getenv("GEMINI_MODEL") or os.getenv("GOOGLE_MODEL") or ""
    ).strip()
    if not model_name:
        raise RuntimeError(
            "GEMINI_MODEL is not configured in backend/.env or environment."
        )
    return model_name


def build_gemini_llm(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """Build ChatGoogleGenerativeAI from environment configuration."""
    model_name = get_gemini_model_name()
    api_key = (
        os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    ).strip()
    kwargs: dict[str, Any] = {
        "model": model_name,
        "temperature": temperature,
    }
    if api_key:
        kwargs["google_api_key"] = api_key
    return ChatGoogleGenerativeAI(**kwargs)


def invoke_structured(
    llm: Any,
    schema_cls: type[TModel],
    messages: list[dict[str, str]],
    budget: LLMBudget,
) -> TModel:
    """Consume one budget slot and parse structured output from real or mocked LLM."""
    budget.consume()
    if hasattr(llm, "with_structured_output"):
        raw = llm.with_structured_output(schema_cls).invoke(messages)
    elif hasattr(llm, "invoke"):
        raw = llm.invoke(messages)
    else:
        raise TypeError("LLM must implement with_structured_output or invoke.")

    if isinstance(raw, schema_cls):
        return raw
    if isinstance(raw, dict):
        return schema_cls.model_validate(raw)
    if hasattr(raw, "content"):
        raw = raw.content
    if isinstance(raw, str):
        return schema_cls.model_validate(json.loads(raw))
    return schema_cls.model_validate(raw)


def action_to_tool_args(action: AgentAction | dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Translate an AgentAction (or raw dict) into (tool_name, tool_args) safely."""
    if isinstance(action, dict):
        tool_name = str(action.get("tool", ""))
        args: dict[str, Any] = {}
        for key, value in action.items():
            # Never forward agent identity or governance overrides; keep unknown arg
            # keys only if present in raw dict so gate rejects forged flags like 'approved'.
            if key in {"tool", "agent"}:
                continue
            args[key] = value
        if tool_name == "list_files" and "path" not in args:
            args["path"] = "."
        elif tool_name == "run_tests" and "timeout" not in args:
            args["timeout"] = 60
        return tool_name, args

    tool_name = action.tool
    if tool_name == "write_file":
        return tool_name, {"path": action.path, "content": action.content}
    if tool_name in {"read_file", "delete_file"}:
        return tool_name, {"path": action.path}
    if tool_name == "list_files":
        return tool_name, {"path": action.path or "."}
    if tool_name == "run_tests":
        return tool_name, {"timeout": action.timeout}
    return tool_name, {"path": action.path}
