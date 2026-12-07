"""Run model-written Python in a child process with a per-session working folder."""

import os
from pathlib import Path
import subprocess
import sys
from typing import Any

# POSIX resource limits; Windows has no `resource` module, so limits are skipped.
try:
    import resource
except ImportError:
    resource = None

TRUNCATED_NOTE = "\n...[output truncated]"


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
        # with only PATH in its environment.
        try:
            completed = subprocess.run(
                [sys.executable, "-I", "-c", code],
                cwd=session_folder,
                env={"PATH": os.environ.get("PATH", "")},
                capture_output=True,
                text=True,
                timeout=self._timeout_seconds,
                preexec_fn=self._limit_resources if resource else None,
            )
        except subprocess.TimeoutExpired as error:
            # The child was killed, so there is no exit code; keep partial output.
            return {
                "stdout": self._clip(error.stdout),
                "stderr": self._clip(error.stderr),
                "exit_code": None,
                "timed_out": True,
            }

        return {
            "stdout": self._clip(completed.stdout),
            "stderr": self._clip(completed.stderr),
            "exit_code": completed.returncode,
            "timed_out": False,
        }

    def _limit_resources(self) -> None:
        """Cap CPU seconds and written file size inside the child before it starts."""
        cpu_seconds = self._timeout_seconds
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        file_bytes = self._max_file_bytes
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_bytes, file_bytes))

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
