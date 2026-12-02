"""The practice tasks must be solvable, strict, and usable with the example agent."""

import sys
from pathlib import Path

import pytest

from agenteval.agents.external import CLIExternalAgent
from agenteval.agents.models import AgentSandbox
from agenteval.graders import DeterministicGrader
from agenteval.sandbox.local import LocalSandbox
from agenteval.tasks import load_tasks
from agenteval.tasks.models import Task, Trajectory

ROOT = Path(__file__).resolve().parents[1]
TASKS = load_tasks(ROOT / "tasks" / "practice")
EXAMPLE_AGENT = ROOT / "examples" / "my_agent" / "agent.py"
KNOWN_BY_EXAMPLE = {"count_words", "sum_numbers", "sort_numbers", "uppercase_name"}


def _passes(task: Task, output: str | None) -> bool:
    """Grade a workspace after writing `output` (or nothing) to the expected file."""
    sandbox = LocalSandbox()
    sandbox.setup(task)
    try:
        if output is not None:
            sandbox.write_file(task.checker.params["path"], output)
        empty = Trajectory(steps=[], final_answer="", total_tokens=0, total_time=0.0)
        return DeterministicGrader().grade(task, empty, AgentSandbox(task, sandbox)).passed
    finally:
        sandbox.teardown()


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_checker_accepts_right_answer_and_rejects_wrong(task: Task) -> None:
    assert task.fixtures, "every practice task needs real input"
    assert _passes(task, task.checker.params["content"] + "\n")
    assert not _passes(task, "done")
    assert not _passes(task, None)


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_example_agent_solves_only_what_it_knows(task: Task) -> None:
    sandbox = LocalSandbox()
    sandbox.setup(task)
    try:
        wrapped = AgentSandbox(task, sandbox)
        trajectory = CLIExternalAgent([sys.executable, str(EXAMPLE_AGENT)]).run(task, wrapped)
        passed = DeterministicGrader().grade(task, trajectory, wrapped).passed
    finally:
        sandbox.teardown()
    assert passed == (task.id in KNOWN_BY_EXAMPLE)
