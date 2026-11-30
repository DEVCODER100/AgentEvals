"""Abstract base class for sandbox environments."""

from abc import ABC, abstractmethod
from typing import Any

from agenteval.tasks.models import Task


class Sandbox(ABC):
    """Abstract base class for isolated execution environments.

    A sandbox provides a controlled, isolated environment where agents
    can execute tasks without affecting the host system. Implementations
    should ensure proper isolation and cleanup.
    """

    @abstractmethod
    def setup(self, task: Task) -> None:
        """Set up the sandbox environment for a task.

        Creates the working directory and writes fixture files from the
        task specification.

        Args:
            task: The task specification containing fixtures and config.
        """
        ...

    @abstractmethod
    def execute(self, command: str, timeout: int | None = None) -> dict[str, Any]:
        """Execute a shell command in the sandbox.

        Args:
            command: The shell command to execute.
            timeout: Optional timeout in seconds. Uses task default if not provided.

        Returns:
            A dict with 'exit_code', 'stdout', 'stderr', and optionally 'timeout'.
        """
        ...

    @abstractmethod
    def read_file(self, path: str) -> str:
        """Read a file from the sandbox.

        Args:
            path: Path relative to sandbox root.

        Returns:
            File contents as string.

        Raises:
            FileNotFoundError: If the file doesn't exist.
        """
        ...

    @abstractmethod
    def write_file(self, path: str, content: str) -> None:
        """Write a file in the sandbox.

        Args:
            path: Path relative to sandbox root.
            content: File contents to write.
        """
        ...

    @abstractmethod
    def list_files(self, path: str = ".") -> list[str]:
        """List files in a directory within the sandbox.

        Args:
            path: Directory path relative to sandbox root. Defaults to root.

        Returns:
            List of file/directory names.
        """
        ...

    @abstractmethod
    def snapshot_state(self) -> dict[str, Any]:
        """Take a snapshot of the sandbox state.

        Used for debugging and trajectory recording.

        Returns:
            A dict containing relevant state information.
        """
        ...

    @abstractmethod
    def teardown(self) -> None:
        """Clean up the sandbox environment.

        Should be called even if an exception occurs. Implementations
        should ensure resources are properly released.
        """
        ...
