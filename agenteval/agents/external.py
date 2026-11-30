"""External agent adapter for evaluating custom agents via CLI or HTTP."""

import json
import subprocess
import time
from abc import ABC, abstractmethod
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

from agenteval.agents.models import Agent, AgentSandbox
from agenteval.tasks.models import Task, Trajectory


class ExternalAgentBase(ABC):
    """Base class for external agent adapters."""

    @abstractmethod
    def run(self, task: Task, sandbox: AgentSandbox) -> Trajectory:
        """Run the external agent on a task."""
        ...


class CLIExternalAgent(ExternalAgentBase, Agent):
    """External agent that runs via a CLI command.

    The CLI command should accept a JSON task spec on stdin and output
    a JSON trajectory on stdout, or use a specific protocol.

    Expected protocol (JSON lines):
    - Input: {"task": TaskDict, "sandbox": {"type": "local", "work_dir": "..."}}
    - Output (per line): {"type": "step", "step": StepDict} or {"type": "finish", "answer": "..."}
    """

    def __init__(
        self,
        command: list[str],
        name: str | None = None,
        timeout: float = 300.0,
        env: dict[str, str] | None = None,
    ) -> None:
        """Initialize the CLI external agent.

        Args:
            command: Command to run (list of args, e.g., ["python", "my_agent.py"]).
            name: Agent name (defaults to command[0]).
            timeout: Total timeout for the agent process.
            env: Additional environment variables.
        """
        self._command = command
        self._name = name or command[0]
        self._timeout = timeout
        self._env = env or {}

    @property
    def name(self) -> str:
        return self._name

    def run(self, task: Task, sandbox: AgentSandbox) -> Trajectory:
        start_time = time.time()

        # Prepare task input
        import os

        task_dict = {
            "id": task.id,
            "category": task.category,
            "difficulty": task.difficulty,
            "description": task.description,
            "prompt": task.prompt,
            "fixtures": [{"path": f.path, "content": f.content} for f in task.fixtures],
            "allowed_tools": [t.value for t in task.allowed_tools],
            "max_steps": task.max_steps,
            "timeout_seconds": task.timeout_seconds,
            "checker": {
                "type": task.checker.type.value,
                "params": task.checker.params,
            },
        }

        sandbox_info = {
            "type": "local",  # We only support local for CLI agents
            "work_dir": str(getattr(sandbox.sandbox, "work_dir", None) or ""),
        }

        input_data = json.dumps({"task": task_dict, "sandbox": sandbox_info})

        # Run the external agent
        env = {**os.environ, **self._env}
        process = subprocess.Popen(
            self._command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )

        try:
            stdout, stderr = process.communicate(input=input_data, timeout=self._timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate()
            raise RuntimeError(f"External agent timed out after {self._timeout}s")

        if process.returncode != 0:
            raise RuntimeError(f"External agent exited with code {process.returncode}: {stderr}")

        # Parse output
        trajectory = self._parse_output(stdout, stderr, time.time() - start_time)
        return trajectory

    def _parse_output(self, stdout: str, stderr: str, total_time: float) -> Trajectory:
        """Parse the external agent's output into a Trajectory."""
        from agenteval.tasks.models import Step

        steps = []
        final_answer = ""
        total_tokens = 0

        for line in stdout.strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue

            if data.get("type") == "step":
                step_data = data.get("step", {})
                steps.append(Step(**step_data))
                total_tokens += step_data.get("token_usage", {}).get("total", 0)
            elif data.get("type") == "finish":
                final_answer = data.get("answer", "")

        if not final_answer:
            final_answer = "External agent completed (no explicit finish)"

        return Trajectory(
            steps=steps,
            final_answer=final_answer,
            total_tokens=total_tokens,
            total_time=total_time,
        )


class HTTPExternalAgent(ExternalAgentBase, Agent):
    """External agent that runs via an HTTP endpoint.

    Expected API contract:
    POST /run
    Request: {"task": TaskDict, "config": AgentConfigDict}
    Response (streaming JSON lines or single JSON):
    - {"type": "step", "step": StepDict}
    - {"type": "finish", "answer": "...", "trajectory": TrajectoryDict}
    """

    def __init__(
        self,
        url: str,
        name: str | None = None,
        timeout: float = 300.0,
        headers: dict[str, str] | None = None,
    ) -> None:
        """Initialize the HTTP external agent.

        Args:
            url: HTTP endpoint URL (e.g., "http://localhost:8000/run").
            name: Agent name (defaults to URL host).
            timeout: Request timeout in seconds.
            headers: Additional HTTP headers (e.g., for auth).
        """
        self._url = url
        self._name = name or url.split("/")[2] if "://" in url else url
        self._timeout = timeout
        self._headers = headers or {}

    @property
    def name(self) -> str:
        return self._name

    def run(self, task: Task, sandbox: AgentSandbox) -> Trajectory:
        start_time = time.time()

        # Prepare task input
        task_dict = {
            "id": task.id,
            "category": task.category,
            "difficulty": task.difficulty,
            "description": task.description,
            "prompt": task.prompt,
            "fixtures": [{"path": f.path, "content": f.content} for f in task.fixtures],
            "allowed_tools": [t.value for t in task.allowed_tools],
            "max_steps": task.max_steps,
            "timeout_seconds": task.timeout_seconds,
            "checker": {
                "type": task.checker.type.value,
                "params": task.checker.params,
            },
        }

        sandbox_info = {
            "type": "local",
            "work_dir": str(getattr(sandbox.sandbox, "work_dir", None) or ""),
        }

        payload = {"task": task_dict, "sandbox": sandbox_info}

        # Make HTTP request
        headers = {"Content-Type": "application/json", **self._headers}

        with httpx.Client(timeout=self._timeout) as client:
            response = client.post(self._url, json=payload, headers=headers)
            response.raise_for_status()

            # Handle streaming or single response
            content_type = response.headers.get("content-type", "")
            if "stream" in content_type or "ndjson" in content_type:
                return self._parse_streaming(response, time.time() - start_time)
            else:
                return self._parse_single(response.json(), time.time() - start_time)

    def _parse_single(self, data: dict[str, Any], total_time: float) -> Trajectory:
        """Parse a single JSON response."""
        from agenteval.tasks.models import Step, Trajectory

        trajectory_data = data.get("trajectory", {})
        steps = [Step(**s) for s in trajectory_data.get("steps", [])]
        final_answer = data.get("answer") or trajectory_data.get("final_answer", "")
        total_tokens = trajectory_data.get("total_tokens", 0)

        return Trajectory(
            steps=steps,
            final_answer=final_answer,
            total_tokens=total_tokens,
            total_time=total_time,
        )

    def _parse_streaming(self, response: httpx.Response, total_time: float) -> Trajectory:
        """Parse streaming JSON lines response."""
        from agenteval.tasks.models import Step, Trajectory

        steps = []
        final_answer = ""
        total_tokens = 0

        for line in response.iter_lines():
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue

            if data.get("type") == "step":
                step_data = data.get("step", {})
                steps.append(Step(**step_data))
                total_tokens += step_data.get("token_usage", {}).get("total", 0)
            elif data.get("type") == "finish":
                final_answer = data.get("answer", "")

        if not final_answer:
            final_answer = "External agent completed (no explicit finish)"

        return Trajectory(
            steps=steps,
            final_answer=final_answer,
            total_tokens=total_tokens,
            total_time=total_time,
        )


class ExternalAgentConfig(BaseModel):
    """Configuration for external agents."""

    model_config = ConfigDict(extra="forbid")

    type: str  # "cli" or "http"
    name: str | None = None
    # CLI options
    command: list[str] | None = None
    env: dict[str, str] | None = None
    # HTTP options
    url: str | None = None
    headers: dict[str, str] | None = None
    timeout: float = 300.0


def create_external_agent(config: ExternalAgentConfig) -> Agent:
    """Factory function to create external agent from config."""
    if config.type == "cli":
        if not config.command:
            raise ValueError("CLI agent requires 'command'")
        return CLIExternalAgent(
            command=config.command,
            name=config.name,
            timeout=config.timeout,
            env=config.env,
        )
    elif config.type == "http":
        if not config.url:
            raise ValueError("HTTP agent requires 'url'")
        return HTTPExternalAgent(
            url=config.url,
            name=config.name,
            timeout=config.timeout,
            headers=config.headers,
        )
    else:
        raise ValueError(f"Unknown external agent type: {config.type}")
