"""The judge is tested with fake clients only: no network, no keys, no real model."""

import json
import os
from pathlib import Path
from typing import Any

import pytest

from agenteval.agents.models import LLMClient
from agenteval.graders import deepeval_judge
from agenteval.graders.deepeval_judge import DeepEvalJudge, create_judge, describe_task
from agenteval.report.insights import build_insights
from agenteval.runner import RunnerConfig, run_evaluation, runner
from agenteval.tasks import load_tasks

PRACTICE = Path(__file__).resolve().parents[1] / "tasks" / "practice"


class FakeClient(LLMClient):
    """Stands in for a judge model and remembers what it was asked."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        self.prompts.append(messages[-1]["content"])
        return {"content": json.dumps({"score": 7, "reason": "fake reason"})}

    @property
    def model_name(self) -> str:
        return "fake-judge"

    @property
    def pricing(self) -> dict[str, float]:
        return {"input": 0.0, "output": 0.0}


def _run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, judge: DeepEvalJudge, agent: str
) -> dict[str, Any]:
    monkeypatch.setattr(runner, "create_judge", lambda spec: judge)
    config = RunnerConfig(
        agents=[agent],
        tasks_dir=PRACTICE,
        task_ids=["sum_numbers"],
        out_db=tmp_path / "j.db",
        judge="ollama:fake",
    )
    run = run_evaluation(config)
    return build_insights(config.out_db, run.run_id, [PRACTICE])


@pytest.mark.parametrize(
    ("agent", "score", "checker_passes"), [("mock:fail", 1.0, 0), ("mock:succeed", 0.0, 1)]
)
def test_judge_score_never_changes_pass_or_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent: str, score: float, checker_passes: int
) -> None:
    judge = DeepEvalJudge("fake", lambda task, output: (score, "because"))
    data = _run(tmp_path, monkeypatch, judge, agent)
    assert data["agents"][0]["passed"] == checker_passes
    if agent == "mock:succeed":
        assert data["agents"][0]["judge_score"] == score
        assert "does not change pass or fail" in " ".join(data["headlines"])
    else:  # the agent crashed, so there is nothing for the judge to read
        assert data["agents"][0]["judge_score"] is None


def test_broken_judge_does_not_fail_the_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(task: str, output: str) -> tuple[float, str]:
        raise ConnectionError("judge is offline")

    data = _run(tmp_path, monkeypatch, DeepEvalJudge("fake", broken), "mock:succeed")
    assert data["agents"][0]["passed"] == 1
    assert data["agents"][0]["judge_errors"] == 1


def test_judge_is_not_shown_the_expected_answer() -> None:
    task = next(t for t in load_tasks(PRACTICE) if t.id == "sum_numbers")
    assert "108" not in describe_task(task)


@pytest.mark.parametrize("spec", ["llama3", "openai:gpt", "ollama:"])
def test_bad_judge_spec_is_rejected(spec: str) -> None:
    with pytest.raises(ValueError, match="Judge must be"):
        create_judge(spec)


@pytest.mark.parametrize("current", [None, ""])
def test_telemetry_is_off_by_default(monkeypatch: pytest.MonkeyPatch, current: str | None) -> None:
    for name in ("DEEPEVAL_TELEMETRY_OPT_OUT", "DEEPEVAL_DISABLE_DOTENV"):
        monkeypatch.delenv(name, raising=False)
        if current is not None:
            monkeypatch.setenv(name, current)
    deepeval_judge._keep_deepeval_private()
    assert os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] == "1"
    assert os.environ["DEEPEVAL_DISABLE_DOTENV"] == "1"


def test_real_geval_with_a_fake_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """DeepEval's own metric code runs; only the model is fake and sockets are blocked."""
    pytest.importorskip("deepeval")
    monkeypatch.chdir(tmp_path)
    for name in ("DEEPEVAL_TELEMETRY_OPT_OUT", "DEEPEVAL_DISABLE_DOTENV", "CONFIDENT_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def no_network(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f"network used: {args}")

    monkeypatch.setattr("socket.socket.connect", no_network)
    client = FakeClient()
    score, reason = deepeval_judge._geval_scorer(client)("Add 1 and 1", "2")

    from deepeval.telemetry.client import telemetry_opt_out

    assert telemetry_opt_out() is True
    assert (score, reason) == (0.7, "fake reason")
    assert "Add 1 and 1" in client.prompts[0]
