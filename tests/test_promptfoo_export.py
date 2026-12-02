"""The promptfoo export must be faithful or say what it left out. No network is used."""

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from agenteval.cli import app
from agenteval.report.promptfoo import build_config, write_config
from agenteval.tasks import Task, load_tasks

PRACTICE = Path(__file__).resolve().parents[1] / "tasks" / "practice"


def _task(checker: str, params: dict[str, str], prompt: str = "Do it") -> Task:
    return Task.model_validate(
        {
            "id": "t",
            "category": "text",
            "difficulty": "easy",
            "description": "d",
            "prompt": prompt,
            "fixtures": [{"path": "in.txt", "content": "input data"}],
            "allowed_tools": ["finish"],
            "max_steps": 2,
            "timeout_seconds": 10,
            "checker": {"type": checker, "params": params},
        }
    )


def test_practice_tasks_all_export() -> None:
    tasks = load_tasks(PRACTICE)
    config, skipped = build_config(tasks, "echo")
    assert skipped == {}
    assert len(config["tests"]) == len(tasks)
    total = next(t for t in config["tests"] if t["description"] == "sum_numbers")
    assert total["assert"] == [{"type": "equals", "value": "108"}]
    assert "numbers.txt" in total["vars"]["task"]
    assert "108" not in total["vars"]["task"]  # the model must not be shown the answer


@pytest.mark.parametrize(
    ("checker", "params", "kind"),
    [
        ("file_contains", {"path": "o", "content": "hi"}, "contains"),
        ("regex_match", {"path": "o", "pattern": r"\d+"}, "regex"),
    ],
)
def test_checker_types_map_to_assertions(checker: str, params: dict[str, str], kind: str) -> None:
    config, _ = build_config([_task(checker, params)], "echo")
    assert config["tests"][0]["assert"][0]["type"] == kind


@pytest.mark.parametrize(
    "task",
    [
        _task("file_exists", {"path": "o"}),
        _task("regex_match", {"path": "o", "pattern": "(?P<a>x)"}),
        _task("file_equates", {"path": "o", "content": "{{name}}"}),
        _task("file_equates", {"path": "o", "content": "x"}, prompt="Fill {% if %}"),
        _task("file_equates", {"path": "o", "content": "file://secrets.txt"}),
    ],
)
def test_tasks_that_would_change_meaning_are_skipped(task: Task) -> None:
    config, skipped = build_config([task], "echo")
    assert config["tests"] == []
    assert skipped["t"]


def test_existing_file_is_not_overwritten(tmp_path: Path) -> None:
    target = tmp_path / "promptfooconfig.yaml"
    target.write_text("mine", encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_config(load_tasks(PRACTICE), "echo", target)
    assert target.read_text(encoding="utf-8") == "mine"


def test_command_writes_valid_yaml(tmp_path: Path) -> None:
    target = tmp_path / "pf.yaml"
    args = ["export-promptfoo", "--tasks", str(PRACTICE), "--output", str(target)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    loaded = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert loaded["providers"] == ["ollama:chat:llama3"]
    assert CliRunner().invoke(app, args).exit_code == 1  # second time: file exists
