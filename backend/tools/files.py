"""Workspace ke andar mehfooz (workspace-only) file tools."""
from __future__ import annotations

import os
from pathlib import Path, PurePosixPath

WORKSPACE = Path(__file__).resolve().parents[1] / "workspace"


def _is_env_name(name: str) -> bool:
    """Return True if a path component targets a .env file or directory."""
    cleaned = name.strip().rstrip(".").lower()
    return (
        cleaned == ".env"
        or cleaned.startswith(".env.")
        or cleaned.endswith(".env")
    )


def _check_no_env_parts(parts: tuple[str, ...]) -> None:
    for part in parts:
        if _is_env_name(part):
            raise PermissionError("Access denied: .env files are blocked.")


def _resolve_workspace_path(
    rel_path: str,
    *,
    allow_root: bool = False,
) -> tuple[Path, Path]:
    """Validate and resolve a relative path strictly inside WORKSPACE."""
    if not isinstance(rel_path, str):
        raise ValueError("Invalid path: path must be a string.")
    if "\x00" in rel_path:
        raise ValueError("Invalid path: null byte is not allowed.")

    normalized = rel_path.replace("\\", "/").strip()
    if not normalized or normalized == ".":
        if not allow_root:
            raise ValueError("Invalid path: file path cannot be empty or '.'.")
        workspace_root = WORKSPACE.resolve()
        return workspace_root, workspace_root

    drive, _ = os.path.splitdrive(rel_path.strip())
    if drive or normalized.startswith("/") or Path(rel_path).is_absolute():
        raise PermissionError(
            "Access denied: absolute paths outside workspace are blocked."
        )

    posix = PurePosixPath(normalized)
    if ".." in posix.parts:
        raise PermissionError("Access denied: path traversal ('..') is blocked.")
    _check_no_env_parts(posix.parts)

    workspace_root = WORKSPACE.resolve()
    target = (workspace_root / posix).resolve()

    if not target.is_relative_to(workspace_root):
        raise PermissionError("Access denied: path resolves outside workspace.")

    rel_resolved = target.relative_to(workspace_root)
    if not allow_root and rel_resolved == Path("."):
        raise ValueError("Invalid path: file path cannot resolve to workspace root.")
    _check_no_env_parts(rel_resolved.parts)

    return workspace_root, target


def read_file(path: str) -> dict:
    """Read a UTF-8 text file inside workspace/."""
    workspace_root, target = _resolve_workspace_path(path, allow_root=False)
    if not target.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if target.is_dir():
        raise IsADirectoryError(f"Path is a directory: {path}")

    content = target.read_text(encoding="utf-8")
    return {
        "path": target.relative_to(workspace_root).as_posix(),
        "content": content,
    }


def write_file(path: str, content: str) -> dict:
    """Write UTF-8 text to a file inside workspace/."""
    if not isinstance(content, str):
        raise TypeError("content must be a string.")

    workspace_root, target = _resolve_workspace_path(path, allow_root=False)
    if target.exists() and target.is_dir():
        raise IsADirectoryError(f"Path is a directory: {path}")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return {
        "path": target.relative_to(workspace_root).as_posix(),
        "bytes_written": len(content.encode("utf-8")),
    }


def delete_file(path: str) -> dict:
    """Delete a file inside workspace/."""
    workspace_root, target = _resolve_workspace_path(path, allow_root=False)
    if not target.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if target.is_dir():
        raise IsADirectoryError(f"Cannot delete directory: {path}")

    rel_posix = target.relative_to(workspace_root).as_posix()
    target.unlink()
    return {
        "path": rel_posix,
        "deleted": True,
    }


def _is_safe_workspace_entry(entry_path: Path, workspace_root: Path) -> bool:
    """Return False for .env entries or symlinks resolving outside workspace/."""
    if _is_env_name(entry_path.name):
        return False
    if entry_path.is_symlink():
        resolved = entry_path.resolve()
        if not resolved.is_relative_to(workspace_root):
            return False
        if any(
            _is_env_name(part)
            for part in resolved.relative_to(workspace_root).parts
        ):
            return False
    return True


def list_files(path: str = ".") -> dict:
    """List workspace-relative files under path, enforcing path and .env checks."""
    workspace_root, target = _resolve_workspace_path(path, allow_root=True)
    if not target.exists():
        raise FileNotFoundError(f"Directory not found: {path}")
    if not target.is_dir():
        raise NotADirectoryError(f"Not a directory: {path}")

    collected: list[str] = []
    for root, dirnames, filenames in os.walk(target, followlinks=False):
        root_path = Path(root)
        dirnames[:] = [
            dirname
            for dirname in sorted(dirnames)
            if _is_safe_workspace_entry(root_path / dirname, workspace_root)
        ]

        for filename in sorted(filenames):
            file_path = root_path / filename
            if _is_safe_workspace_entry(file_path, workspace_root):
                collected.append(file_path.relative_to(workspace_root).as_posix())

    rel_dir = target.relative_to(workspace_root).as_posix()
    return {
        "path": rel_dir,
        "files": sorted(collected),
    }
