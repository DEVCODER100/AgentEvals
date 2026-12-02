"""Agent models and interfaces."""

from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any

from agenteval.sandbox.base import Sandbox
from agenteval.tasks.models import Task, ToolName, Trajectory


class LLMClient(ABC):
    """Abstract base class for LLM clients."""

    @abstractmethod
    def complete(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Call the LLM and return the response.

        Args:
            messages: List of messages in OpenAI format.
            tools: Optional list of tool definitions.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.

        Returns:
            Dict with 'content', 'tool_calls', 'usage' (input/output tokens), 'model'.
        """
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the model name for logging/cost estimation."""
        ...

    @property
    @abstractmethod
    def pricing(self) -> dict[str, float]:
        """Return pricing per 1M tokens: {'input': float, 'output': float}."""
        ...


class Agent(ABC):
    """Abstract base class for agents.

    An agent implements the run() method which executes a task in a sandbox
    and returns a Trajectory containing all steps, tool calls, and observations.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the agent name for identification."""
        ...

    @abstractmethod
    def run(self, task: Task, sandbox: "AgentSandbox") -> Trajectory:
        """Run the agent on a task.

        Args:
            task: The task specification.
            sandbox: The sandbox environment to execute in.

        Returns:
            A Trajectory containing all steps and the final answer.
        """
        ...


class AgentToolError(Exception):
    """Raised when an agent tool fails."""

    def __init__(self, tool_name: str, message: str, original_error: Exception | None = None):
        self.tool_name = tool_name
        self.message = message
        self.original_error = original_error
        super().__init__(f"Tool '{tool_name}' failed: {message}")


class AgentSandbox:
    """Wrapper around Sandbox that enforces tool restrictions and step limits.

    This class provides the tool interface to agents, enforcing:
    - allowed_tools from the task
    - max_steps limit
    - Proper logging of each tool call in the trajectory
    """

    def __init__(self, task: Task, sandbox: Sandbox, seed: int | None = None):
        self.task = task
        self.sandbox = sandbox
        self.seed = seed
        self.steps: list[dict[str, Any]] = []
        self.step_count = 0
        self.finished = False
        self.final_answer = ""

    @property
    def allowed_tools(self) -> set[str]:
        """Get the set of allowed tool names."""
        return {t.value for t in self.task.allowed_tools}

    def _check_tool_allowed(self, tool_name: str) -> None:
        """Check if a tool is allowed."""
        if tool_name not in self.allowed_tools:
            raise AgentToolError(
                tool_name,
                f"Tool not in allowed_tools: {sorted(self.allowed_tools)}",
            )

    def _check_step_limit(self) -> None:
        """Check if we've exceeded the step limit."""
        if self.step_count >= self.task.max_steps:
            raise AgentToolError(
                "step_limit",
                f"Exceeded max_steps ({self.task.max_steps})",
            )

    def _record_step(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        observation: str,
        token_usage: dict[str, int] | None = None,
    ) -> None:
        """Record a step in the trajectory."""
        self.steps.append(
            {
                "step_number": self.step_count + 1,
                "tool_name": tool_name,
                "tool_input": tool_input,
                "observation": observation,
                "token_usage": token_usage or {},
                "timestamp": datetime.now(UTC).isoformat(),
            }
        )
        self.step_count += 1

    def read_file(self, path: str) -> str:
        """Read a file from the sandbox."""
        self._check_tool_allowed(ToolName.READ_FILE.value)
        self._check_step_limit()

        try:
            content = self.sandbox.read_file(path)
            self._record_step(
                ToolName.READ_FILE.value,
                {"path": path},
                content,
            )
            return content
        except Exception as e:
            obs = f"Error reading file: {e}"
            self._record_step(
                ToolName.READ_FILE.value,
                {"path": path},
                obs,
            )
            raise AgentToolError(ToolName.READ_FILE.value, str(e), e) from e

    def write_file(self, path: str, content: str) -> None:
        """Write a file to the sandbox."""
        self._check_tool_allowed(ToolName.WRITE_FILE.value)
        self._check_step_limit()

        try:
            self.sandbox.write_file(path, content)
            obs = f"Successfully wrote {len(content)} bytes to {path}"
            self._record_step(
                ToolName.WRITE_FILE.value,
                {"path": path, "content": content},
                obs,
            )
        except Exception as e:
            obs = f"Error writing file: {e}"
            self._record_step(
                ToolName.WRITE_FILE.value,
                {"path": path, "content": content},
                obs,
            )
            raise AgentToolError(ToolName.WRITE_FILE.value, str(e), e) from e

    def list_dir(self, path: str = ".") -> list[str]:
        """List files in a directory."""
        self._check_tool_allowed(ToolName.LIST_DIR.value)
        self._check_step_limit()

        try:
            files = self.sandbox.list_files(path)
            obs = "\n".join(files) if files else "(empty)"
            self._record_step(
                ToolName.LIST_DIR.value,
                {"path": path},
                obs,
            )
            return files
        except Exception as e:
            obs = f"Error listing directory: {e}"
            self._record_step(
                ToolName.LIST_DIR.value,
                {"path": path},
                obs,
            )
            raise AgentToolError(ToolName.LIST_DIR.value, str(e), e) from e

    def run_shell(self, command: str, timeout: int | None = None) -> dict[str, Any]:
        """Execute a shell command in the sandbox."""
        self._check_tool_allowed(ToolName.RUN_SHELL.value)
        self._check_step_limit()

        try:
            result = self.sandbox.execute(command, timeout)
            obs = (
                f"exit_code: {result['exit_code']}\nstdout: {result['stdout']}"
                f"\nstderr: {result['stderr']}"
            )
            if result.get("timed_out"):
                obs += "\n[TIMED OUT]"
            self._record_step(
                ToolName.RUN_SHELL.value,
                {"command": command, "timeout": timeout},
                obs,
            )
            return result
        except Exception as e:
            obs = f"Error executing command: {e}"
            self._record_step(
                ToolName.RUN_SHELL.value,
                {"command": command, "timeout": timeout},
                obs,
            )
            raise AgentToolError(ToolName.RUN_SHELL.value, str(e), e) from e

    def finish(self, answer: str) -> None:
        """Finish the task with a final answer."""
        self._check_tool_allowed(ToolName.FINISH.value)

        self.finished = True
        self.final_answer = answer
        self._record_step(
            ToolName.FINISH.value,
            {"answer": answer},
            f"Task finished with answer: {answer}",
        )

    def build_trajectory(self, total_time: float) -> Trajectory:
        """Build a Trajectory from recorded steps."""
        from agenteval.tasks.models import Step

        steps = [Step(**s) for s in self.steps]
        total_tokens = sum(s.token_usage.get("total_tokens", 0) for s in steps)

        return Trajectory(
            steps=steps,
            final_answer=self.final_answer,
            total_tokens=total_tokens,
            total_time=total_time,
        )
