"""Sandbox environments for isolated task execution.

This module provides sandbox implementations for running tasks in
isolated environments:

- LocalSandbox: Uses local filesystem + subprocess (NOT secure, for CI/dev only)
- DockerSandbox: Uses Docker containers (secure, recommended for production)

Example:
    from agenteval.sandbox import create_sandbox

    sandbox = create_sandbox("docker")
    sandbox.setup(task)
    result = sandbox.execute("ls -la")
    sandbox.teardown()
"""

from typing import Any

from agenteval.sandbox.base import Sandbox
from agenteval.sandbox.docker import DockerSandbox, is_docker_available
from agenteval.sandbox.local import LocalSandbox

__all__ = [
    "Sandbox",
    "LocalSandbox",
    "DockerSandbox",
    "is_docker_available",
    "create_sandbox",
]


def create_sandbox(sandbox_type: str = "local", **kwargs: Any) -> Sandbox:
    """Factory function to create a sandbox instance.

    Args:
        sandbox_type: Type of sandbox - "local" or "docker".
        **kwargs: Additional arguments passed to the sandbox constructor.

    Returns:
        A Sandbox instance.

    Raises:
        ValueError: If sandbox_type is unknown.
        RuntimeError: If Docker is requested but not available.
    """
    if sandbox_type == "local":
        return LocalSandbox(**kwargs)
    elif sandbox_type == "docker":
        if not is_docker_available():
            raise RuntimeError(
                "Docker is not available. Please install Docker or use 'local' sandbox."
            )
        return DockerSandbox(**kwargs)
    else:
        raise ValueError(f"Unknown sandbox type: {sandbox_type}. Use 'local' or 'docker'.")
