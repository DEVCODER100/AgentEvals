"""Optional extra score from DeepEval's G-Eval metric.

This never decides pass or fail: the task's own checker does that. The score is a
model's opinion, stored beside the checker result for comparison.

DeepEval is only imported after `_keep_deepeval_private`, because it reads these
settings at import time.
"""

import importlib.util
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agenteval.agents.llm_clients import LLMClientConfig, create_llm_client
from agenteval.agents.models import AgentSandbox, LLMClient
from agenteval.tasks.models import Task, Trajectory

GRADER_NAME = "deepeval_geval"
MAX_TEXT = 4000
STEPS = [
    "Read the task and its input files in 'input'.",
    "Check whether the result in 'actual output' does exactly what the task asks.",
    "Penalise wrong values, missing items, extra text and wrong formatting.",
]


@dataclass
class JudgeScore:
    """The judge's opinion of one trial."""

    score: float  # 0.0 to 1.0
    passed: bool
    reason: str
    model: str


def _keep_deepeval_private() -> None:
    """Switch off telemetry and .env loading unless the user explicitly set them.

    An empty value counts as unset, because DeepEval treats it as "telemetry on".
    Its .env loading is off so it cannot pull unrelated keys into this process.
    """
    for name in ("DEEPEVAL_TELEMETRY_OPT_OUT", "DEEPEVAL_DISABLE_DOTENV"):
        if not os.environ.get(name):
            os.environ[name] = "1"


def _judge_model(client: LLMClient) -> Any:
    """Wrap an AgentEval model client so DeepEval can use it as the judge."""
    from deepeval.models.base_model import DeepEvalBaseLLM

    class ClientJudge(DeepEvalBaseLLM):  # type: ignore[misc]
        def load_model(self) -> LLMClient:
            return client

        def generate(self, prompt: str) -> str:
            reply = client.complete([{"role": "user", "content": prompt}])
            return str(reply.get("content", ""))

        async def a_generate(self, prompt: str) -> str:
            return self.generate(prompt)

        def get_model_name(self) -> str:
            return client.model_name

    return ClientJudge(client.model_name)


def _geval_scorer(client: LLMClient) -> Callable[[str, str], tuple[float, str]]:
    """Build the function that asks G-Eval for a score and a reason."""
    _keep_deepeval_private()
    from deepeval.metrics import GEval
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    model = _judge_model(client)

    def score(task_text: str, output: str) -> tuple[float, str]:
        metric = GEval(
            name="Task quality",
            evaluation_steps=STEPS,
            evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
            model=model,
            async_mode=False,
        )
        metric.measure(LLMTestCase(input=task_text, actual_output=output), _show_indicator=False)
        return float(metric.score), str(metric.reason)

    return score


def describe_task(task: Task) -> str:
    """The instructions and input files. The checker's expected answer is left out."""
    files = "\n".join(f"--- {f.path}\n{f.content[:MAX_TEXT]}" for f in task.fixtures)
    return f"Task:\n{task.prompt}\nInput files:\n{files or '(none)'}"


def describe_result(task: Task, trajectory: Trajectory, sandbox: AgentSandbox) -> str:
    """What the agent produced: the checked file and its closing answer."""
    parts = []
    path = task.checker.params.get("path")
    if path:
        try:
            parts.append(f"File {path}:\n{sandbox.sandbox.read_file(path)[:MAX_TEXT]}")
        except (OSError, FileNotFoundError):
            parts.append(f"File {path} was not created.")
    parts.append(f"Final answer: {trajectory.final_answer[:MAX_TEXT] or '(none)'}")
    return "\n".join(parts)


class DeepEvalJudge:
    """Scores finished trials with a judge model."""

    def __init__(
        self,
        model_name: str,
        scorer: Callable[[str, str], tuple[float, str]],
        threshold: float = 0.5,
    ) -> None:
        self.model_name = model_name
        self._scorer = scorer
        self._threshold = threshold

    def score(self, task: Task, trajectory: Trajectory, sandbox: AgentSandbox) -> JudgeScore:
        value, reason = self._scorer(
            describe_task(task), describe_result(task, trajectory, sandbox)
        )
        return JudgeScore(value, value >= self._threshold, reason, self.model_name)


def create_judge(spec: str) -> DeepEvalJudge:
    """Build a judge from `ollama:<model>` or `anthropic:<model>`."""
    provider, _, model = spec.partition(":")
    if provider not in ("ollama", "anthropic") or not model:
        raise ValueError("Judge must be ollama:<model> or anthropic:<model>")
    if importlib.util.find_spec("deepeval") is None:
        raise ValueError("The judge needs DeepEval. Run: uv sync --extra deepeval")
    client = create_llm_client(LLMClientConfig(provider=provider, model=model))
    return DeepEvalJudge(spec, _geval_scorer(client))
