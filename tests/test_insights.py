"""Insights must be built only from what a real run recorded."""

import sys
from pathlib import Path

from agenteval.report.insights import build_insights
from agenteval.runner import RunnerConfig, run_evaluation

ROOT = Path(__file__).resolve().parents[1]

WRONG_AGENT = """
import json, pathlib, sys
work = pathlib.Path(json.load(sys.stdin)["sandbox"]["work_dir"])
(work / "sum.txt").write_text("7")
step = {"step_number": 1, "tool_name": "write_file",
        "tool_input": {"path": "sum.txt", "content": "7"},
        "observation": "written", "timestamp": "2026-01-01T00:00:00Z"}
print(json.dumps({"type": "step", "step": step}))
print(json.dumps({"type": "finish", "answer": "done"}))
"""


def _insights(tmp_path: Path, agent: str) -> dict:  # type: ignore[type-arg]
    config = RunnerConfig(
        agents=[agent],
        tasks_dir=ROOT / "tasks" / "practice",
        task_ids=["sum_numbers"],
        out_db=tmp_path / "i.db",
    )
    run = run_evaluation(config)
    return build_insights(config.out_db, run.run_id, [config.tasks_dir])


def test_wrong_answer_shows_expected_and_written(tmp_path: Path) -> None:
    script = tmp_path / "wrong.py"
    script.write_text(WRONG_AGENT, encoding="utf-8")
    data = _insights(tmp_path, f"cli:{Path(sys.executable).as_posix()} {script.as_posix()}")
    failure = data["failures"][0]
    assert failure["kind"] == "wrong_content"
    assert failure["written"] == "7"
    assert "108" in failure["expected"]


def test_crash_is_reported_as_crash(tmp_path: Path) -> None:
    script = tmp_path / "boom.py"
    script.write_text("raise SystemExit(3)", encoding="utf-8")
    data = _insights(tmp_path, f"cli:{Path(sys.executable).as_posix()} {script.as_posix()}")
    assert data["problems"][0]["kind"] == "crashed"
    assert data["failures"][0]["written"] is None
