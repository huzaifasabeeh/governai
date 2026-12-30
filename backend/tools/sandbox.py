"""Workspace ke tests ek band (isolated) Docker container mein chalata hai."""
import subprocess
import uuid
from pathlib import Path

IMAGE = "governai-sandbox"
WORKSPACE = Path(__file__).resolve().parents[1] / "workspace"


def run_tests(timeout: int = 60) -> dict:
    name = f"governai-{uuid.uuid4().hex[:8]}"
    cmd = [
        "docker", "run", "--rm", "--name", name,
        "--network", "none",                      # internet band
        "--memory", "512m", "--cpus", "1",
        "--pids-limit", "128",
        "--read-only", "--tmpfs", "/tmp",         # sirf /tmp mein likh sakta hai
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--user", "1000:1000",                    # root nahi
        "-v", f"{WORKSPACE}:/workspace:ro",
        "-e", "PYTHONPATH=/workspace/src",
        "-e", "PYTHONDONTWRITEBYTECODE=1",
        IMAGE,
        "python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        return {"passed": False, "exit_code": None,
                "output": f"Timeout: {timeout}s se zyada laga"}
    return {"passed": r.returncode == 0, "exit_code": r.returncode,
            "output": (r.stdout + r.stderr)[-4000:]}


if __name__ == "__main__":
    print(run_tests())
