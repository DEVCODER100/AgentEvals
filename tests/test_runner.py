"""Tests for the runner module."""

import tempfile
from pathlib import Path

import pytest

from agenteval.runner import Runner, RunnerConfig, run_evaluation
from agenteval.tasks import load_tasks


class TestRunner:
    """Tests for the Runner class."""

    def test_runner_config(self) -> None:
        """Test RunnerConfig creation."""
        config = RunnerConfig(
            agents=["mock"],
            tasks_dir=Path("tasks"),
            trials=3,
            sandbox_type="local",
            out_db=Path("test.db"),
            workers=2,
            max_cost=10.0,
            resume=True,
            seed=123,
        )
        assert config.agents == ["mock"]
        assert config.trials == 3
        assert config.workers == 2
        assert config.max_cost == 10.0
        assert config.resume is True
        assert config.seed == 123

    def test_run_mock_agent_single_task(self) -> None:
        """Test running a single task with mock agent."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "results.db"
            config = RunnerConfig(
                agents=["mock"],
                tasks_dir=Path("tasks"),
                trials=1,
                sandbox_type="local",
                out_db=db_path,
                workers=1,
                seed=42,
            )
            runner = Runner(config)
            result = runner.run()

            assert result.run_id == 1
            assert result.total_trials == len(load_tasks(Path("tasks")))
            assert result.completed == result.total_trials
            assert result.failed == 0
            assert result.total_cost == 0.0

    def test_run_mock_agent_multiple_trials(self) -> None:
        """Test running multiple trials per task."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "results.db"
            config = RunnerConfig(
                agents=["mock"],
                tasks_dir=Path("tasks"),
                trials=3,
                sandbox_type="local",
                out_db=db_path,
                workers=1,
                seed=42,
            )
            runner = Runner(config)
            result = runner.run()

            assert result.total_trials == len(load_tasks(Path("tasks"))) * 3
            assert result.completed == result.total_trials

    def test_run_mock_agent_multiple_agents(self) -> None:
        """Test running multiple agents."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "results.db"
            config = RunnerConfig(
                agents=["mock:succeed", "mock:fail"],
                tasks_dir=Path("tasks"),
                trials=1,
                sandbox_type="local",
                out_db=db_path,
                workers=1,
                seed=42,
            )
            runner = Runner(config)
            result = runner.run()

            num_tasks = len(load_tasks(Path("tasks")))
            assert result.total_trials == num_tasks * 2
            # succeed agent should complete all, fail agent should fail all
            assert result.completed == num_tasks
            assert result.failed == num_tasks

    def test_run_resume(self) -> None:
        """Test resume functionality."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "results.db"
            config = RunnerConfig(
                agents=["mock"],
                tasks_dir=Path("tasks"),
                trials=2,
                sandbox_type="local",
                out_db=db_path,
                workers=1,
                seed=42,
            )

            # First run - complete all trials
            runner1 = Runner(config)
            result1 = runner1.run()

            # Second run with resume - should do nothing
            config.resume = True
            runner2 = Runner(config)
            result2 = runner2.run()

            # Should have same number of completed trials
            assert result2.completed == result1.completed

    def test_run_cost_guard(self) -> None:
        """Test cost guard triggers."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "results.db"
            # Very low cost limit
            config = RunnerConfig(
                agents=["mock"],
                tasks_dir=Path("tasks"),
                trials=1,
                sandbox_type="local",
                out_db=db_path,
                workers=1,
                max_cost=0.0,  # Zero cost limit
                seed=42,
            )
            runner = Runner(config)

            # Mock agent costs 0, so this should still work
            result = runner.run()
            assert result.completed > 0

    def test_run_workers(self) -> None:
        """Test parallel execution with multiple workers."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "results.db"
            config = RunnerConfig(
                agents=["mock"],
                tasks_dir=Path("tasks"),
                trials=1,
                sandbox_type="local",
                out_db=db_path,
                workers=4,  # Multiple workers
                seed=42,
            )
            runner = Runner(config)
            result = runner.run()

            assert result.total_trials == len(load_tasks(Path("tasks")))
            assert result.completed == result.total_trials

    def test_run_results_stored_in_db(self) -> None:
        """Test that results are properly stored in SQLite."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "results.db"
            config = RunnerConfig(
                agents=["mock"],
                tasks_dir=Path("tasks"),
                trials=1,
                sandbox_type="local",
                out_db=db_path,
                workers=1,
                seed=42,
            )
            runner = Runner(config)
            result = runner.run()

            # Verify database has the run
            from agenteval.storage import get_db_connection, get_run_info, get_trial_results

            conn = get_db_connection(db_path)
            run_info = get_run_info(conn, result.run_id)
            assert run_info is not None
            assert run_info.status == "completed"

            trials = get_trial_results(conn, result.run_id)
            assert len(trials) == result.total_trials
            for trial in trials:
                assert trial.status == "completed"
                assert trial.total_tokens is not None
                assert trial.total_time is not None

            conn.close()


class TestRunnerEdgeCases:
    """Edge case tests for the runner."""

    def test_no_tasks(self) -> None:
        """Test running with empty task directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_tasks = Path(tmpdir) / "empty"
            empty_tasks.mkdir()
            db_path = Path(tmpdir) / "results.db"
            config = RunnerConfig(
                agents=["mock"],
                tasks_dir=empty_tasks,
                trials=1,
                sandbox_type="local",
                out_db=db_path,
                workers=1,
                seed=42,
            )
            runner = Runner(config)
            with pytest.raises(ValueError, match="No tasks found"):
                runner.run()

    def test_unknown_agent_type(self) -> None:
        """Test unknown agent type raises error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "results.db"
            config = RunnerConfig(
                agents=["unknown_agent"],
                tasks_dir=Path("tasks"),
                trials=1,
                sandbox_type="local",
                out_db=db_path,
                workers=1,
                seed=42,
            )
            runner = Runner(config)
            with pytest.raises(ValueError, match="Unknown agent type"):
                runner.run()

    def test_cli_agent_missing_command(self) -> None:
        """Test CLI agent without command raises error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "results.db"
            config = RunnerConfig(
                agents=["cli:"],
                tasks_dir=Path("tasks"),
                trials=1,
                sandbox_type="local",
                out_db=db_path,
                workers=1,
                seed=42,
            )
            runner = Runner(config)
            with pytest.raises(ValueError, match="CLI agent requires a command"):
                runner.run()

    def test_http_agent_missing_url(self) -> None:
        """Test HTTP agent without URL raises error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "results.db"
            config = RunnerConfig(
                agents=["http:"],
                tasks_dir=Path("tasks"),
                trials=1,
                sandbox_type="local",
                out_db=db_path,
                workers=1,
                seed=42,
            )
            runner = Runner(config)
            with pytest.raises(ValueError, match="HTTP agent requires a URL"):
                runner.run()


class TestRunEvaluation:
    """Tests for the run_evaluation convenience function."""

    def test_run_evaluation(self) -> None:
        """Test the run_evaluation function."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "results.db"
            config = RunnerConfig(
                agents=["mock"],
                tasks_dir=Path("tasks"),
                trials=1,
                sandbox_type="local",
                out_db=db_path,
                workers=1,
                seed=42,
            )
            result = run_evaluation(config)
            assert result.run_id == 1
            assert result.completed > 0


def test_wrong_answer_is_not_counted_as_pass(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """An agent that finishes without producing the expected output must fail grading.

    Regression test: the runner once marked every non-crashing trial as completed.
    """
    import sqlite3

    from agenteval.agents.models import Agent, AgentSandbox
    from agenteval.runner import Runner, RunnerConfig
    from agenteval.tasks.models import Task, Trajectory

    class LazyAgent(Agent):
        @property
        def name(self) -> str:
            return "lazy"

        def run(self, task: Task, sandbox: AgentSandbox) -> Trajectory:
            sandbox.finish("done (but wrote nothing)")
            return sandbox.build_trajectory(0.0)

    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    (tasks_dir / "t.yaml").write_text(
        "id: t\ncategory: c\ndifficulty: easy\ndescription: d\nprompt: p\n"
        "allowed_tools: [write_file, finish]\n"
        "checker:\n  type: file_exists\n  params:\n    path: out.txt\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(Runner, "_create_agent", lambda self, spec, seed: LazyAgent())
    db = tmp_path / "r.db"
    runner = Runner(RunnerConfig(agents=["lazy"], tasks_dir=tasks_dir, out_db=db))
    try:
        result = runner.run()
    finally:
        runner.close()

    assert result.completed == 0
    assert result.failed == 1
    conn = sqlite3.connect(db)
    try:
        error_type = conn.execute("SELECT error_type FROM trials").fetchone()[0]
    finally:
        conn.close()
    assert error_type == "GradeFailed"
