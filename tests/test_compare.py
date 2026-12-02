"""The comparison and gate, using runs from the offline mock agent."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from agenteval.cli import app
from agenteval.metrics.compare import bootstrap_range, compare_runs
from agenteval.runner import RunnerConfig, run_evaluation
from agenteval.storage import get_db_connection

PRACTICE = Path(__file__).resolve().parents[1] / "tasks" / "practice"
TASKS = ["sum_numbers", "count_words", "sort_numbers", "uppercase_name"]


def _run(db: Path, failing: tuple[str, ...] = (), tasks: list[str] | None = None) -> int:
    """A real mock run, then mark chosen tasks failed to create a known change."""
    config = RunnerConfig(
        agents=["mock:succeed"], tasks_dir=PRACTICE, task_ids=tasks or TASKS, out_db=db
    )
    run_id = run_evaluation(config).run_id
    conn = get_db_connection(db)
    for task in failing:
        conn.execute(
            "UPDATE trials SET status='failed' WHERE run_id=? AND task_id=?", (run_id, task)
        )
    conn.commit()
    conn.close()
    return run_id


def test_drop_fails_the_gate_and_names_the_tasks(tmp_path: Path) -> None:
    db = tmp_path / "c.db"
    old, new = _run(db), _run(db, failing=("sum_numbers",))
    result = compare_runs(db, old, db, new)
    agent = result.agents[0]
    assert not result.passed
    assert agent.change == pytest.approx(-0.25)
    assert agent.worse == ["sum_numbers"]
    assert agent.verdict == "Not enough evidence of a real change"  # fails anyway


def test_improvement_passes(tmp_path: Path) -> None:
    db = tmp_path / "c.db"
    old, new = _run(db, failing=tuple(TASKS)), _run(db)
    result = compare_runs(db, old, db, new)
    assert result.passed
    assert result.agents[0].verdict == "Clear improvement"


def test_drop_equal_to_threshold_is_allowed(tmp_path: Path) -> None:
    db = tmp_path / "c.db"
    old, new = _run(db), _run(db, failing=("sum_numbers",))
    assert compare_runs(db, old, db, new, threshold=0.25).passed
    assert not compare_runs(db, old, db, new, threshold=0.24).passed


def test_missing_task_fails_even_if_the_score_looks_the_same(tmp_path: Path) -> None:
    db = tmp_path / "c.db"
    old, new = _run(db), _run(db, tasks=TASKS[:2])
    result = compare_runs(db, old, db, new)
    assert not result.passed
    assert result.agents[0].missing == ["sort_numbers", "uppercase_name"]


def test_bootstrap_is_repeatable_and_needs_two_tasks() -> None:
    differences = [0.0, -1.0, 0.0, 1.0, -1.0]
    assert bootstrap_range(differences) == bootstrap_range(differences)
    assert bootstrap_range([1.0]) is None


def test_gate_command_exit_codes(tmp_path: Path) -> None:
    db = tmp_path / "c.db"
    args = ["gate", "--db", str(db)]
    assert CliRunner().invoke(app, args).exit_code == 2  # no runs at all
    _run(db)
    assert CliRunner().invoke(app, args).exit_code == 2  # only one run
    _run(db)
    assert CliRunner().invoke(app, args).exit_code == 0
    _run(db, failing=("sum_numbers",))
    failed = CliRunner().invoke(app, args)
    assert failed.exit_code == 1
    assert "GATE FAILED" in failed.output
    assert CliRunner().invoke(app, [*args, "--threshold", "5"]).exit_code == 2


def test_insights_command_lists_patterns(tmp_path: Path) -> None:
    db = tmp_path / "c.db"
    config = RunnerConfig(agents=["mock:fail"], tasks_dir=PRACTICE, task_ids=TASKS, out_db=db)
    run_evaluation(config)
    result = CliRunner().invoke(app, ["insights", "--db", str(db)])
    assert result.exit_code == 0, result.output
    assert "Top failure patterns" in result.output
    assert "The agent crashed: 4 trials" in result.output
    assert "Intentional failure" in result.output


def test_compare_endpoint(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from agenteval.report.web.server import create_app

    db = tmp_path / "c.db"
    old, new = _run(db), _run(db, failing=("sum_numbers",))
    client = TestClient(create_app(db, PRACTICE.parent), base_url="http://127.0.0.1")
    data = client.get(f"/api/compare?before={old}&after={new}").json()
    assert data["passed"] is False
    assert "sum_numbers" in data["agents"][0]["worse"]
    assert client.get(f"/api/compare?before={old}&after=99").status_code == 404
    assert client.get(f"/api/compare?before={old}&after={new}&threshold=7").status_code == 400
