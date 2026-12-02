"""Regression tests for real-model adapters, sandbox containment and answer secrecy."""

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from agenteval.agents.external import CLIExternalAgent
from agenteval.agents.llm_clients import LLMClientConfig, create_llm_client
from agenteval.agents.models import AgentSandbox
from agenteval.agents.react import ReActAgent
from agenteval.sandbox.local import LocalSandbox
from agenteval.tasks.models import Checker, CheckerType, Task, ToolName


def _task() -> Task:
    return Task(
        id="t",
        category="c",
        difficulty="easy",
        description="d",
        prompt="write hi to a.txt",
        allowed_tools=[ToolName.WRITE_FILE, ToolName.FINISH],
        max_steps=4,
        checker=Checker(type=CheckerType.FILE_EQUATES, params={"path": "a.txt", "content": "hi"}),
    )


def _fake_provider(provider: str, seen: list[dict[str, Any]]) -> httpx.MockTransport:
    """A stand-in model server: first asks to write a file, then to finish."""

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        name, args = ("write_file", {"path": "a.txt", "content": "hi"})
        if len(seen) > 1:
            name, args = ("finish", {"answer": "done"})
        if provider == "ollama":
            call = {"function": {"name": name, "arguments": args}}
            body: dict[str, Any] = {
                "message": {"content": "", "tool_calls": [call]},
                "prompt_eval_count": 7,
                "eval_count": 3,
            }
        else:
            block = {"type": "tool_use", "id": f"id{len(seen)}", "name": name, "input": args}
            body = {"content": [block], "usage": {"input_tokens": 7, "output_tokens": 3}}
        return httpx.Response(200, json=body)

    return httpx.MockTransport(handler)


@pytest.mark.parametrize("provider", ["ollama", "anthropic"])
def test_react_agent_works_with_provider_format(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-value")
    client = create_llm_client(LLMClientConfig(provider=provider, model="m"))
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(client, "_client", httpx.Client(transport=_fake_provider(provider, seen)))
    sandbox = LocalSandbox()
    task = _task()
    sandbox.setup(task)
    try:
        trajectory = ReActAgent(client).run(task, AgentSandbox(task, sandbox))
        assert sandbox.read_file("a.txt") == "hi"
    finally:
        sandbox.teardown()

    assert [s.tool_name for s in trajectory.steps] == ["write_file", "finish"]
    assert trajectory.total_tokens == 20
    assert any(m["role"] == "user" for m in seen[0]["messages"])
    if provider == "anthropic":
        assert seen[1]["messages"][-1]["content"][0]["type"] == "tool_result"


@pytest.mark.parametrize("path", ["../outside.txt", "sub/../../outside.txt"])
def test_sandbox_refuses_paths_outside_workspace(path: str) -> None:
    sandbox = LocalSandbox()
    sandbox.setup(_task())
    try:
        with pytest.raises(PermissionError):
            sandbox.write_file(path, "x")
    finally:
        sandbox.teardown()


def test_sandbox_shell_does_not_see_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_API_KEY", "should-not-leak")
    sandbox = LocalSandbox()
    sandbox.setup(_task())
    try:
        result = sandbox.execute("python -c \"import os; print(os.environ.get('MY_API_KEY'))\"")
    finally:
        sandbox.teardown()
    assert "should-not-leak" not in result["stdout"]


def test_external_agent_never_receives_the_checker(tmp_path: Path) -> None:
    script = tmp_path / "echo.py"
    script.write_text(
        "import json,sys\n"
        "data = json.load(sys.stdin)\n"
        "print(json.dumps({'type': 'finish', 'answer': ','.join(data['task'])}))\n",
        encoding="utf-8",
    )
    sandbox = LocalSandbox()
    task = _task()
    sandbox.setup(task)
    try:
        agent = CLIExternalAgent([sys.executable, str(script)])
        answer = agent.run(task, AgentSandbox(task, sandbox)).final_answer
    finally:
        sandbox.teardown()
    assert "prompt" in answer
    assert "checker" not in answer
