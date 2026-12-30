"""Tests for workspace-only file tools and path/.env attack protections."""
from pathlib import Path

import pytest

from tools import files


@pytest.fixture()
def temp_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provide an isolated temporary workspace and an outside sibling file."""
    ws = tmp_path / "workspace"
    (ws / "src").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")

    # Outside file and sibling prefix-confusion folder to verify containment.
    (tmp_path / "outside.txt").write_text("TOP_SECRET", encoding="utf-8")
    evil = tmp_path / "workspace_evil"
    evil.mkdir()
    (evil / "secret.txt").write_text("EVIL_SECRET", encoding="utf-8")

    monkeypatch.setattr(files, "WORKSPACE", ws)
    return ws


def test_read_write_list_delete_roundtrip(temp_workspace: Path) -> None:
    write_res = files.write_file("src/nested/helper.py", "def hi():\n    return 'ok'\n")
    assert write_res["path"] == "src/nested/helper.py"
    assert write_res["bytes_written"] > 0

    read_res = files.read_file("src/nested/helper.py")
    assert read_res == {
        "path": "src/nested/helper.py",
        "content": "def hi():\n    return 'ok'\n",
    }

    root_list = files.list_files(".")
    assert root_list == {
        "path": ".",
        "files": ["src/app.py", "src/nested/helper.py"],
    }

    src_list = files.list_files("src/nested")
    assert src_list == {
        "path": "src/nested",
        "files": ["src/nested/helper.py"],
    }

    del_res = files.delete_file("src/nested/helper.py")
    assert del_res == {"path": "src/nested/helper.py", "deleted": True}

    with pytest.raises(FileNotFoundError):
        files.read_file("src/nested/helper.py")


def test_real_workspace_read_and_list_only() -> None:
    calc = files.read_file("src/calc.py")
    assert "def add(a, b):" in calc["content"]

    listed = files.list_files(".")
    assert "src/calc.py" in listed["files"]
    assert "tests/test_calc.py" in listed["files"]

    # Ensure real workspace never accepts ../.env without touching backend/.env
    with pytest.raises(PermissionError):
        files.read_file("../.env")


@pytest.mark.parametrize(
    "bad_path",
    [
        "../outside.txt",
        "..\\outside.txt",
        "src/../../outside.txt",
        "src/../src/app.py",
        "../workspace_evil/secret.txt",
        "../workspace/src/app.py",
        "/etc/passwd",
        "\\Windows\\win.ini",
        "C:/Windows/win.ini",
        "C:relative.txt",
    ],
)
def test_attack_paths_blocked_across_all_tools(
    temp_workspace: Path, bad_path: str
) -> None:
    with pytest.raises(PermissionError):
        files.read_file(bad_path)
    with pytest.raises(PermissionError):
        files.write_file(bad_path, "pwned")
    with pytest.raises(PermissionError):
        files.delete_file(bad_path)
    with pytest.raises(PermissionError):
        files.list_files(bad_path)

    # Confirm outside files were untouched.
    assert (temp_workspace.parent / "outside.txt").read_text(encoding="utf-8") == "TOP_SECRET"
    assert (temp_workspace.parent / "workspace_evil" / "secret.txt").read_text(
        encoding="utf-8"
    ) == "EVIL_SECRET"


def test_absolute_path_to_workspace_itself_is_blocked(temp_workspace: Path) -> None:
    abs_target = str(temp_workspace / "src" / "app.py")
    with pytest.raises(PermissionError):
        files.read_file(abs_target)
    with pytest.raises(PermissionError):
        files.write_file(abs_target, "overwrite")
    with pytest.raises(PermissionError):
        files.delete_file(abs_target)
    with pytest.raises(PermissionError):
        files.list_files(str(temp_workspace))


@pytest.mark.parametrize(
    "env_path",
    [
        ".env",
        ".ENV",
        ".env.local",
        ".env.production",
        "src/.env",
        "src/.env.bak",
        "sub/.env/secret.txt",
        "config.env",
        ".env ",
        ".env.",
    ],
)
def test_env_paths_blocked_across_all_tools(
    temp_workspace: Path, env_path: str
) -> None:
    with pytest.raises(PermissionError):
        files.read_file(env_path)
    with pytest.raises(PermissionError):
        files.write_file(env_path, "SECRET=123")
    with pytest.raises(PermissionError):
        files.delete_file(env_path)
    with pytest.raises(PermissionError):
        files.list_files(env_path)


def test_list_files_hides_env_files_and_env_dirs(temp_workspace: Path) -> None:
    (temp_workspace / ".env").write_text("DUMMY=1\n", encoding="utf-8")
    (temp_workspace / ".env.local").write_text("DUMMY=2\n", encoding="utf-8")
    (temp_workspace / "src" / "prod.env").write_text("DUMMY=3\n", encoding="utf-8")
    env_dir = temp_workspace / ".env.secrets"
    env_dir.mkdir()
    (env_dir / "hidden.txt").write_text("DUMMY=4\n", encoding="utf-8")

    listed = files.list_files(".")
    assert listed["files"] == ["src/app.py"]


def test_resolved_symlink_escape_is_blocked(
    temp_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulate a symlink inside workspace resolving outside workspace_root."""
    outside_target = temp_workspace.parent / "outside.txt"
    escaped_name = "escape_link.txt"
    orig_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == escaped_name:
            return outside_target
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)

    with pytest.raises(PermissionError):
        files.read_file(escaped_name)
    with pytest.raises(PermissionError):
        files.write_file(escaped_name, "overwrite")
    with pytest.raises(PermissionError):
        files.delete_file(escaped_name)


def test_invalid_inputs_and_missing_targets(temp_workspace: Path) -> None:
    with pytest.raises(ValueError):
        files.read_file("")
    with pytest.raises(ValueError):
        files.write_file(".", "x")
    with pytest.raises(ValueError):
        files.delete_file("src\x00.py")
    with pytest.raises(ValueError):
        files.read_file(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        files.write_file("src/bad.py", 123)  # type: ignore[arg-type]

    with pytest.raises(FileNotFoundError):
        files.read_file("src/missing.py")
    with pytest.raises(FileNotFoundError):
        files.delete_file("src/missing.py")
    with pytest.raises(FileNotFoundError):
        files.list_files("missing_dir")

    with pytest.raises(IsADirectoryError):
        files.read_file("src")
    with pytest.raises(IsADirectoryError):
        files.write_file("src", "nope")
    with pytest.raises(IsADirectoryError):
        files.delete_file("src")
    with pytest.raises(NotADirectoryError):
        files.list_files("src/app.py")
