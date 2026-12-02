"""Local subprocess-based sandbox implementation.

This sandbox uses a temporary directory on the host filesystem and
executes commands via subprocess. It is NOT secure and should only
be used for development and CI environments where isolation is not
a security requirement.
"""

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from agenteval.sandbox.base import Sandbox
from agenteval.tasks.models import Task


class LocalSandbox(Sandbox):
    """Local filesystem sandbox using subprocess.

    WARNING: This sandbox provides NO security isolation. Commands run
    with the same privileges as the calling process. Use only for
    development, testing, and CI where Docker is not available.

    For production evaluations, use DockerSandbox instead.
    """

    def __init__(self, work_dir: str | None = None) -> None:
        """Initialize the local sandbox.

        Args:
            work_dir: Optional custom working directory. If not provided,
                     a temporary directory will be created.
        """
        self._work_dir: Path | None = Path(work_dir) if work_dir else None
        self._temp_dir: Path | None = None
        self._start_time: float = 0.0

    def _resolve(self, path: str) -> Path:
        """Resolve a workspace path, refusing anything that leaves the workspace."""
        if self._work_dir is None:
            raise RuntimeError("Sandbox not set up. Call setup() first.")
        root = self._work_dir.resolve()
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            raise PermissionError(f"Path is outside the sandbox: {path}")
        return target

    def _safe_env(self) -> dict[str, str]:
        """Environment for shell commands, without variables that look like secrets."""
        words = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")
        env = {k: v for k, v in os.environ.items() if not any(w in k.upper() for w in words)}
        env["HOME"] = str(self._work_dir)
        return env

    def setup(self, task: Task) -> None:
        """Set up the sandbox with task fixtures.

        Creates a temporary working directory and writes all fixture
        files from the task specification.
        """
        if self._work_dir is None:
            self._temp_dir = Path(tempfile.mkdtemp(prefix="agenteval_"))
            self._work_dir = self._temp_dir / "workspace"
        else:
            self._work_dir = Path(self._work_dir)

        self._work_dir.mkdir(parents=True, exist_ok=True)
        self._start_time = time.time()

        # Write fixture files
        for fixture in task.fixtures:
            fixture_path = self._resolve(fixture.path)
            fixture_path.parent.mkdir(parents=True, exist_ok=True)
            fixture_path.write_text(fixture.content, encoding="utf-8")

    def execute(self, command: str, timeout: int | None = None) -> dict[str, Any]:
        """Execute a shell command in the sandbox.

        Args:
            command: The shell command to execute.
            timeout: Optional timeout in seconds.

        Returns:
            Dict with 'exit_code', 'stdout', 'stderr', and 'timed_out' flag.
        """
        if self._work_dir is None:
            raise RuntimeError("Sandbox not set up. Call setup() first.")

        timeout = timeout or 120

        try:
            result = subprocess.run(
                command,
                shell=True,
                cwd=self._work_dir,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=self._safe_env(),
            )
            return {
                "exit_code": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "timed_out": False,
            }
        except subprocess.TimeoutExpired as e:
            return {
                "exit_code": -1,
                "stdout": e.stdout.decode() if e.stdout else "",
                "stderr": e.stderr.decode() if e.stderr else "",
                "timed_out": True,
            }

    def read_file(self, path: str) -> str:
        """Read a file from the sandbox.

        Args:
            path: Path relative to sandbox root.

        Returns:
            File contents as string.

        Raises:
            FileNotFoundError: If the file doesn't exist.
        """
        if self._work_dir is None:
            raise RuntimeError("Sandbox not set up. Call setup() first.")

        file_path = self._resolve(path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        return file_path.read_text(encoding="utf-8")

    def write_file(self, path: str, content: str) -> None:
        """Write a file in the sandbox.

        Args:
            path: Path relative to sandbox root.
            content: File contents to write.
        """
        if self._work_dir is None:
            raise RuntimeError("Sandbox not set up. Call setup() first.")

        file_path = self._resolve(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")

    def list_files(self, path: str = ".") -> list[str]:
        """List files in a directory within the sandbox.

        Args:
            path: Directory path relative to sandbox root. Defaults to root.

        Returns:
            List of file/directory names.
        """
        if self._work_dir is None:
            raise RuntimeError("Sandbox not set up. Call setup() first.")

        dir_path = self._resolve(path)
        if not dir_path.exists():
            return []

        return [p.name for p in dir_path.iterdir()]

    def snapshot_state(self) -> dict[str, Any]:
        """Take a snapshot of the sandbox state.

        Returns:
            Dict with workspace path, elapsed time, and file listing.
        """
        if self._work_dir is None:
            return {"status": "not_initialized"}

        elapsed = time.time() - self._start_time
        files = []
        for root, _dirs, filenames in os.walk(self._work_dir):
            for f in filenames:
                rel_root = Path(root).relative_to(self._work_dir)
                files.append(str(rel_root / f))

        return {
            "workspace": str(self._work_dir),
            "elapsed_seconds": elapsed,
            "files": sorted(files),
        }

    def teardown(self) -> None:
        """Clean up the sandbox environment.

        Removes the temporary directory if one was created.
        """
        if self._temp_dir and self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=True)
        self._temp_dir = None
        self._work_dir = None

    @property
    def work_dir(self) -> Path | None:
        """Return the current working directory."""
        return self._work_dir
