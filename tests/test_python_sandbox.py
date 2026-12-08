"""Unit tests for the python_sandbox builtin tool and PythonSandbox limits."""

import os
from pathlib import Path
import subprocess
import time

from app.artifact_store import ArtifactStore
from app.builtin_tools import BuiltinTools
from app.memory_store import MemoryStore
from app.models import ToolContext
from app.upload_store import UploadStore
from app.python_sandbox import PythonSandbox
from app.tool_registry import ToolRegistry

FIZZBUZZ_CODE = """
for number in range(1, 16):
    if number % 15 == 0:
        print("FizzBuzz")
    elif number % 3 == 0:
        print("Fizz")
    elif number % 5 == 0:
        print("Buzz")
    else:
        print(number)
"""


def _make_sandbox(tmp_path: Path, timeout_seconds: int = 5) -> PythonSandbox:
    """Create a sandbox rooted in a temp folder with small limits."""
    return PythonSandbox(
        working_folder=tmp_path / "sandbox",
        timeout_seconds=timeout_seconds,
        max_output_chars=200,
        max_file_bytes=1_000_000,
    )


def test_run_python_tool_prints_fizzbuzz(tmp_path: Path) -> None:
    """The builtin run_python tool takes only `code` and returns printed output."""
    memory_store = MemoryStore(tmp_path / "factory.db")
    builtins = BuiltinTools(memory_store, _make_sandbox(tmp_path))
    registry = ToolRegistry(builtins.build(["python_sandbox"]))
    context = ToolContext(
        agent_id="math_bot",
        session_id="sess-1",
        state={},
        artifacts=ArtifactStore(tmp_path / "artifacts", "/artifacts"),
        uploads=UploadStore(tmp_path / "uploads", 1000, [".csv"]),
    )

    schema = registry.build_ollama_schemas()[0]["function"]
    trace = registry.execute("run_python", {"code": FIZZBUZZ_CODE}, context)

    assert schema["parameters"]["required"] == ["code"]
    assert trace.succeeded is True
    assert trace.result["stdout"].split() == [
        "1", "2", "Fizz", "4", "Buzz", "Fizz", "7", "8",
        "Fizz", "Buzz", "11", "Fizz", "13", "14", "FizzBuzz",
    ]
    assert trace.result["exit_code"] == 0
    assert trace.result["timed_out"] is False


def test_run_stops_code_that_runs_past_the_timeout(tmp_path: Path) -> None:
    """An endless loop is killed and reported as timed out."""
    sandbox = _make_sandbox(tmp_path, timeout_seconds=1)

    endless_code = "print('start', flush=True)\nwhile True: pass"

    result = sandbox.run("math_bot", "sess-1", endless_code)

    assert result["timed_out"] is True
    assert result["exit_code"] is None
    assert result["stdout"] == "start\n"


def test_timeout_also_kills_processes_the_code_started(tmp_path: Path) -> None:
    """A process spawned by timed-out code does not outlive the run."""
    sandbox = _make_sandbox(tmp_path, timeout_seconds=1)
    spawning_code = (
        "import subprocess, sys\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "open('child.pid', 'w').write(str(child.pid))\n"
        "while True: pass"
    )

    result = sandbox.run("math_bot", "sess-1", spawning_code)
    child_pid = int((tmp_path / "sandbox" / "math_bot" / "sess-1" / "child.pid").read_text())
    time.sleep(0.2)

    assert result["timed_out"] is True
    assert not _is_running(child_pid)


def _is_running(pid: int) -> bool:
    """Return True if a live (non-zombie) process has this pid."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return bool(state.stdout.strip()) and not state.stdout.strip().startswith("Z")


def test_files_persist_within_a_session_only(tmp_path: Path) -> None:
    """A file written in one run is readable later in that session, not in others."""
    sandbox = _make_sandbox(tmp_path)
    read_code = "from pathlib import Path\nprint(Path('total.txt').exists())"

    sandbox.run("math_bot", "sess-1", "open('total.txt', 'w').write('42')")

    assert sandbox.run("math_bot", "sess-1", read_code)["stdout"] == "True\n"
    assert sandbox.run("math_bot", "sess-2", read_code)["stdout"] == "False\n"


def test_run_caps_long_output_and_reports_errors(tmp_path: Path) -> None:
    """Output past max_output_chars is cut; a failing script returns its exit code."""
    sandbox = _make_sandbox(tmp_path)

    noisy = sandbox.run("math_bot", "sess-1", "print('x' * 5000)")
    failing = sandbox.run("math_bot", "sess-1", "raise SystemExit('boom')")

    assert noisy["stdout"].startswith("x" * 200)
    assert len(noisy["stdout"]) < 300
    assert failing["exit_code"] == 1
    assert "boom" in failing["stderr"]
