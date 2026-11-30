"""Report generator: pulls data from SQLite and creates evaluation reports."""

import sqlite3
from pathlib import Path
from typing import Any

from agenteval.metrics import (
    RunMetrics,
    compute_run_metrics,
)
from agenteval.storage.queries import get_run_info, get_trial_results, get_trial_trajectory


class ReportGenerator:
    """Generates evaluation reports from a results database."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row

    def close(self) -> None:
        """Close database connection."""
        if self.conn:
            self.conn.close()

    def __del__(self) -> None:
        self.close()

    def load_run_data(
        self, run_id: int
    ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, str]]]:
        """
        Load all data needed for a run report.

        Returns:
            Tuple of (run_info, trial_results, task_info)
        """
        # Get run info
        run_record = get_run_info(self.conn, run_id)
        if not run_record:
            raise ValueError(f"Run {run_id} not found")

        # Get trial results
        trial_records = get_trial_results(self.conn, run_id)

        # Convert trial records to dict format expected by metrics
        trial_results = []
        for t in trial_records:
            # Count steps for completed trials
            steps_taken = 0
            if t.trajectory_id:
                step_records = get_trial_trajectory(self.conn, t.trajectory_id)
                steps_taken = len(step_records)

            trial_results.append(
                {
                    "id": t.id,
                    "run_id": t.run_id,
                    "task_id": t.task_id,
                    "agent_name": t.agent_name,
                    "trial_index": t.trial_index,
                    "seed": t.seed,
                    "started_at": t.started_at,
                    "finished_at": t.finished_at,
                    "status": t.status,
                    "trajectory_id": t.trajectory_id,
                    "total_tokens": t.total_tokens,
                    "total_time": t.total_time,
                    "cost_usd": t.cost_usd,
                    "error_type": t.error_type,
                    "error_message": t.error_message,
                    "success": t.status == "completed",
                    "steps_taken": steps_taken,
                }
            )

        # Get task info (category, difficulty) from the task directory
        # We need to load tasks to get this info
        import sys

        sys.path.insert(0, str(self.db_path.parent))
        from agenteval.tasks import load_tasks

        tasks = load_tasks(Path(run_record.task_dir))
        task_info = {}
        for task in tasks:
            task_info[task.id] = {
                "category": task.category,
                "difficulty": task.difficulty,
            }

        # Build run info dict
        run_info = {
            "id": run_record.id,
            "started_at": run_record.started_at,
            "finished_at": run_record.finished_at,
            "agent_configs": run_record.agent_configs,
            "task_dir": run_record.task_dir,
            "sandbox_type": run_record.sandbox_type,
            "num_trials": run_record.num_trials,
            "max_cost": run_record.max_cost,
            "git_commit": run_record.git_commit,
            "framework_version": run_record.framework_version,
            "status": run_record.status,
        }

        return run_info, trial_results, task_info

    def get_failed_trajectories(
        self, run_id: int, limit_per_agent: int = 5
    ) -> dict[str, list[dict[str, Any]]]:
        """
        Get failed trajectories for the report, limited per agent.

        Returns:
            Dict mapping agent_name -> list of trajectory dicts with steps
        """
        trial_records = get_trial_results(self.conn, run_id)

        failed_by_agent: dict[str, list[dict[str, Any]]] = {}

        for trial in trial_records:
            if trial.status != "completed":
                agent = trial.agent_name
                if agent not in failed_by_agent:
                    failed_by_agent[agent] = []

                if len(failed_by_agent[agent]) >= limit_per_agent:
                    continue

                # Get trajectory steps
                steps = []
                if trial.trajectory_id:
                    step_records = get_trial_trajectory(self.conn, trial.trajectory_id)
                    for step in step_records:
                        steps.append(
                            {
                                "step_number": step.step_number,
                                "tool_name": step.tool_name,
                                "tool_input": step.tool_input,
                                "observation": step.observation,
                                "token_usage": step.token_usage,
                                "timestamp": step.timestamp,
                            }
                        )

                failed_by_agent[agent].append(
                    {
                        "trial_id": trial.id,
                        "task_id": trial.task_id,
                        "trial_index": trial.trial_index,
                        "seed": trial.seed,
                        "status": trial.status,
                        "error_type": trial.error_type,
                        "error_message": trial.error_message,
                        "total_time": trial.total_time,
                        "total_tokens": trial.total_tokens,
                        "cost_usd": trial.cost_usd,
                        "steps": steps,
                    }
                )

        return failed_by_agent

    def compute_metrics(self, run_id: int) -> RunMetrics:
        """Compute metrics for a run."""
        run_info, trial_results, task_info = self.load_run_data(run_id)
        agents = list({t["agent_name"] for t in trial_results})
        n_trials = run_info["num_trials"]

        return compute_run_metrics(
            run_id=run_id,
            all_trial_results=trial_results,
            task_info=task_info,
            n_trials_per_task=n_trials,
            agents=agents,
            compute_cis=True,
            ci_confidence=0.95,
            ci_resamples=1000,
            random_seed=42,
        )


def generate_report(
    db_path: str | Path,
    run_id: int,
    output_path: str | Path,
    format: str = "markdown",
    include_trajectories: bool = True,
) -> str:
    """
    Generate a report for a run.

    Args:
        db_path: Path to SQLite database
        run_id: Run ID to generate report for
        output_path: Path to write report file
        format: Output format ("markdown" or "html")
        include_trajectories: Whether to include failed trajectories

    Returns:
        The generated report content as string
    """
    generator = ReportGenerator(db_path)
    try:
        run_info, trial_results, task_info = generator.load_run_data(run_id)
        metrics = generator.compute_metrics(run_id)

        failed_trajectories = {}
        if include_trajectories:
            failed_trajectories = generator.get_failed_trajectories(run_id, limit_per_agent=5)

        if format == "markdown":
            from agenteval.report.templates import render_markdown_report

            content = render_markdown_report(
                run_info=run_info,
                metrics=metrics,
                trial_results=trial_results,
                task_info=task_info,
                failed_trajectories=failed_trajectories,
            )
        elif format == "html":
            from agenteval.report.templates import render_html_report

            content = render_html_report(
                run_info=run_info,
                metrics=metrics,
                trial_results=trial_results,
                task_info=task_info,
                failed_trajectories=failed_trajectories,
            )
        else:
            raise ValueError(f"Unknown format: {format}")

        output_path = Path(output_path)
        output_path.write_text(content, encoding="utf-8")
        return content
    finally:
        generator.close()


def list_runs(db_path: str | Path) -> list[dict[str, Any]]:
    """List all runs in the database."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.execute("SELECT * FROM runs ORDER BY id DESC")
    runs = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return runs
