"""Mock agent for testing the pipeline without LLM costs."""

import random
import shlex

from agenteval.agents.models import Agent, AgentSandbox
from agenteval.sandbox.base import Sandbox
from agenteval.tasks.models import Task, ToolName, Trajectory


class MockAgent(Agent):
    """Deterministic mock agent for testing.

    Can be configured to:
    - Always succeed (default)
    - Always fail
    - Behave randomly with a seed
    """

    def __init__(
        self,
        name: str = "mock",
        behavior: str = "succeed",
        seed: int | None = None,
    ) -> None:
        """Initialize the mock agent.

        Args:
            name: Agent name.
            behavior: One of 'succeed', 'fail', 'random'.
            seed: Random seed for 'random' behavior.
        """
        self._name = name
        self._behavior = behavior
        self._seed = seed
        self._rng = random.Random(seed) if seed is not None else random

    @property
    def name(self) -> str:
        return self._name

    def run(self, task: Task, sandbox: AgentSandbox | Sandbox) -> Trajectory:
        import time

        start_time = time.time()

        # Check if sandbox is already an AgentSandbox wrapper
        agent_sandbox = (
            sandbox if isinstance(sandbox, AgentSandbox) else AgentSandbox(task, sandbox)
        )

        if self._behavior == "succeed":
            self._run_succeed(task, agent_sandbox)
        elif self._behavior == "fail":
            self._run_fail(task, agent_sandbox)
        elif self._behavior == "random":
            self._run_random(task, agent_sandbox)
        else:
            raise ValueError(f"Unknown behavior: {self._behavior}")

        total_time = time.time() - start_time
        return agent_sandbox.build_trajectory(total_time)

    def _run_succeed(self, task: Task, sandbox: AgentSandbox) -> None:
        """Execute a simple success strategy based on task category."""
        # List files to see what's there
        if ToolName.LIST_DIR.value in sandbox.allowed_tools:
            sandbox.list_dir(".")

        # Try to read input files
        for fixture in task.fixtures:
            if ToolName.READ_FILE.value in sandbox.allowed_tools:
                try:
                    sandbox.read_file(fixture.path)
                except Exception:
                    pass

        # Write output based on checker
        if ToolName.WRITE_FILE.value in sandbox.allowed_tools:
            checker = task.checker
            if checker.type.value == "file_exists":
                path = checker.params.get("path", "output.txt")
                sandbox.write_file(path, "done")
            elif checker.type.value == "file_contains":
                path = checker.params.get("path", "output.txt")
                content = checker.params.get("content", "success")
                sandbox.write_file(path, content)
            elif checker.type.value == "file_equates":
                path = checker.params.get("path", "output.txt")
                content = checker.params.get("content", "success")
                sandbox.write_file(path, content)
            elif checker.type.value == "command_exit_code":
                # Write a script that exits with the expected code
                path = checker.params.get("path", "script.sh")
                code = checker.params.get("code", 0)
                sandbox.write_file(path, f"exit {code}")

        elif ToolName.RUN_SHELL.value in sandbox.allowed_tools:
            # No write_file tool: fall back to the shell for the simple file checkers.
            checker = task.checker
            path = str(checker.params.get("path", "output.txt"))
            if checker.type.value in ("file_exists", "file_contains", "file_equates"):
                content = str(checker.params.get("content", "done"))
                sandbox.run_shell(f"echo {shlex.quote(content)} > {shlex.quote(path)}")

        sandbox.finish("Task completed successfully")

    def _run_fail(self, task: Task, sandbox: AgentSandbox) -> None:
        """Execute a failing strategy."""
        # Do nothing and finish with error - then raise to mark trial as failed
        sandbox.finish("Intentional failure for testing")
        raise RuntimeError("Intentional failure for testing")

    def _run_random(self, task: Task, sandbox: AgentSandbox) -> None:
        """Execute random actions."""
        actions = []

        if ToolName.LIST_DIR.value in sandbox.allowed_tools:
            actions.append(("list_dir", {"path": "."}))
        if ToolName.READ_FILE.value in sandbox.allowed_tools and task.fixtures:
            actions.append(("read_file", {"path": task.fixtures[0].path}))
        if ToolName.WRITE_FILE.value in sandbox.allowed_tools:
            actions.append(("write_file", {"path": "random.txt", "content": "random"}))
        if ToolName.RUN_SHELL.value in sandbox.allowed_tools:
            actions.append(("run_shell", {"command": "echo hello"}))

        # Perform random subset of actions
        num_actions = self._rng.randint(1, min(len(actions), task.max_steps))
        chosen = self._rng.sample(actions, num_actions)

        for tool_name, tool_input in chosen:
            try:
                getattr(sandbox, tool_name)(**tool_input)
            except Exception:
                pass

        sandbox.finish("Random actions completed")


# Convenience function for common test configurations
def create_mock_agent(
    name: str = "mock",
    succeed: bool = True,
    seed: int | None = None,
) -> MockAgent:
    """Create a mock agent with common settings."""
    behavior = "succeed" if succeed else "fail"
    return MockAgent(name=name, behavior=behavior, seed=seed)
