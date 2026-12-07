"""Run model-written Python in a child process with a per-session working folder."""

import os
from pathlib import Path
import signal
import subprocess
import sys
from typing import Any

TRUNCATED_NOTE = "\n...[output truncated]"

# Runs inside the child: apply POSIX limits (skipped on Windows, which has no
# `resource` module), then run the model's code read from stdin. Setting limits
# here instead of in preexec_fn avoids preexec_fn's deadlock risk in threaded servers.
BOOTSTRAP = """
import sys
try:
    import resource
    cpu_seconds, file_bytes = int(sys.argv[1]), int(sys.argv[2])
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    resource.setrlimit(resource.RLIMIT_FSIZE, (file_bytes, file_bytes))
except ImportError:
    pass
exec(compile(sys.stdin.read(), "<sandbox>", "exec"), {"__name__": "__main__"})
"""


class PythonSandbox:
    """Run code with `python -I`, a time limit, capped output, and size limits."""

    def __init__(
        self,
        working_folder: Path,
        timeout_seconds: int,
        max_output_chars: int,
        max_file_bytes: int,
    ) -> None:
        """Store where sessions run and the limits applied to every run."""
        self._working_folder = working_folder
        self._timeout_seconds = timeout_seconds
        self._max_output_chars = max_output_chars
        self._max_file_bytes = max_file_bytes

    def run(self, agent_id: str, session_id: str, code: str) -> dict[str, Any]:
        """Run code in the session's folder and return stdout, stderr, and exit code."""
        # Step 1: Each session gets its own folder, so files persist between turns.
        session_folder = self._working_folder / agent_id / session_id
        session_folder.mkdir(parents=True, exist_ok=True)

        # Step 2: Run isolated Python (-I ignores env vars and user site-packages)
        # with only PATH in its environment, in its own process group.
        # The CPU cap is a backstop one second past the wall-clock timeout.
        limits = [str(self._timeout_seconds + 1), str(self._max_file_bytes)]
        process = subprocess.Popen(
            [sys.executable, "-I", "-c", BOOTSTRAP, *limits],
            cwd=session_folder,
            env={"PATH": os.environ.get("PATH", "")},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )

        # Step 3: Wait for the result; on timeout kill the whole process group so
        # anything the code spawned dies too, then keep the partial output.
        try:
            stdout, stderr = process.communicate(code, timeout=self._timeout_seconds)
        except subprocess.TimeoutExpired:
            self._kill_group(process)
            stdout, stderr = process.communicate()
            return {
                "stdout": self._clip(stdout),
                "stderr": self._clip(stderr),
                "exit_code": None,
                "timed_out": True,
            }

        return {
            "stdout": self._clip(stdout),
            "stderr": self._clip(stderr),
            "exit_code": process.returncode,
            "timed_out": False,
        }

    def _kill_group(self, process: subprocess.Popen) -> None:
        """Kill the child and every process it started (POSIX), or just the child."""
        if not hasattr(os, "killpg"):
            process.kill()
            return
        # macOS raises PermissionError when the group leader has already exited.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            process.kill()

    def _clip(self, output: str | bytes | None) -> str:
        """Return output as text, cut to max_output_chars with a note if longer."""
        # TimeoutExpired carries bytes (or None) even when text=True was used.
        if output is None:
            return ""
        text = output
        if isinstance(output, bytes):
            text = output.decode("utf-8", "replace")
        if len(text) <= self._max_output_chars:
            return text
        return text[: self._max_output_chars] + TRUNCATED_NOTE
