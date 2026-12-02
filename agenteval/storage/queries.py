"""Query layer for AgentEval storage."""

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any


@dataclass
class RunRecord:
    """A single evaluation run."""

    id: int
    started_at: str
    finished_at: str | None
    agent_configs: list[dict[str, Any]]
    task_dir: str
    sandbox_type: str
    num_trials: int
    max_cost: float | None
    git_commit: str | None
    framework_version: str | None
    status: str


@dataclass
class TrialRecord:
    """A single trial result."""

    id: int
    run_id: int
    task_id: str
    agent_name: str
    trial_index: int
    seed: int
    started_at: str
    finished_at: str | None
    status: str
    trajectory_id: int | None
    total_tokens: int | None
    total_time: float | None
    cost_usd: float | None
    error_type: str | None
    error_message: str | None


@dataclass
class StepRecord:
    """A single trajectory step."""

    id: int
    trial_id: int
    step_number: int
    tool_name: str
    tool_input: dict[str, Any]
    observation: str
    token_usage: dict[str, int] | None
    timestamp: str


def insert_run(
    conn: sqlite3.Connection,
    agent_configs: list[dict[str, Any]],
    task_dir: str,
    sandbox_type: str,
    num_trials: int,
    max_cost: float | None,
    git_commit: str | None,
    framework_version: str,
) -> int:
    """Insert a new run and return its ID."""
    cursor = conn.execute(
        """
        INSERT INTO runs (started_at, agent_configs, task_dir, sandbox_type,
        num_trials, max_cost, git_commit, framework_version, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running')
        """,
        (
            datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            json.dumps(agent_configs),
            task_dir,
            sandbox_type,
            num_trials,
            max_cost,
            git_commit,
            framework_version,
        ),
    )
    conn.commit()
    assert cursor.lastrowid is not None  # INSERT always sets a rowid
    return cursor.lastrowid


def update_run_status(conn: sqlite3.Connection, run_id: int, status: str) -> None:
    """Update run status and finished_at if completing."""
    if status in ("completed", "interrupted"):
        conn.execute(
            "UPDATE runs SET status = ?, finished_at = ? WHERE id = ?",
            (status, datetime.now(UTC).isoformat().replace("+00:00", "Z"), run_id),
        )
    else:
        conn.execute("UPDATE runs SET status = ? WHERE id = ?", (status, run_id))
    conn.commit()


def insert_trial(
    conn: sqlite3.Connection,
    run_id: int,
    task_id: str,
    agent_name: str,
    trial_index: int,
    seed: int,
) -> int:
    """Insert a new trial and return its ID."""
    cursor = conn.execute(
        """
        INSERT INTO trials (run_id, task_id, agent_name, trial_index, seed, started_at, status)
        VALUES (?, ?, ?, ?, ?, ?, 'pending')
        """,
        (
            run_id,
            task_id,
            agent_name,
            trial_index,
            seed,
            datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        ),
    )
    conn.commit()
    assert cursor.lastrowid is not None  # INSERT always sets a rowid
    return cursor.lastrowid


def update_trial_started(conn: sqlite3.Connection, trial_id: int) -> None:
    """Mark trial as running."""
    conn.execute(
        "UPDATE trials SET status = 'running' WHERE id = ?",
        (trial_id,),
    )
    conn.commit()


def update_trial_completed(
    conn: sqlite3.Connection,
    trial_id: int,
    trajectory_id: int | None,
    total_tokens: int | None,
    total_time: float | None,
    cost_usd: float | None,
) -> None:
    """Mark trial as completed with results."""
    conn.execute(
        """
        UPDATE trials
        SET status = 'completed', finished_at = ?, trajectory_id = ?, total_tokens = ?,
        total_time = ?, cost_usd = ?
        WHERE id = ?
        """,
        (
            datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            trajectory_id,
            total_tokens,
            total_time,
            cost_usd,
            trial_id,
        ),
    )
    conn.commit()


def update_trial_failed(
    conn: sqlite3.Connection,
    trial_id: int,
    error_type: str,
    error_message: str,
) -> None:
    """Mark trial as failed with error info."""
    conn.execute(
        """
        UPDATE trials
        SET status = 'failed', finished_at = ?, error_type = ?, error_message = ?
        WHERE id = ?
        """,
        (datetime.now(UTC).isoformat().replace("+00:00", "Z"), error_type, error_message, trial_id),
    )
    conn.commit()


def update_trial_timeout(conn: sqlite3.Connection, trial_id: int) -> None:
    """Mark trial as timed out."""
    conn.execute(
        """
        UPDATE trials
        SET status = 'timeout', finished_at = ?
        WHERE id = ?
        """,
        (datetime.now(UTC).isoformat().replace("+00:00", "Z"), trial_id),
    )
    conn.commit()


def insert_trajectory_step(
    conn: sqlite3.Connection,
    trial_id: int,
    step_number: int,
    tool_name: str,
    tool_input: dict[str, Any],
    observation: str,
    token_usage: dict[str, int] | None,
    timestamp: str,
) -> int:
    """Insert a trajectory step."""
    cursor = conn.execute(
        """
        INSERT INTO trajectory_steps (trial_id, step_number, tool_name, tool_input, observation,
        token_usage, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            trial_id,
            step_number,
            tool_name,
            json.dumps(tool_input),
            observation,
            json.dumps(token_usage) if token_usage else None,
            timestamp,
        ),
    )
    conn.commit()
    assert cursor.lastrowid is not None  # INSERT always sets a rowid
    return cursor.lastrowid


def insert_grader_result(
    conn: sqlite3.Connection,
    trial_id: int,
    grader_name: str,
    passed: bool,
    score: float | None,
    details: dict[str, Any],
) -> None:
    """Store an extra grader's opinion. It does not change the trial's status."""
    conn.execute(
        """
        INSERT INTO grader_results (trial_id, grader_name, passed, score, details)
        VALUES (?, ?, ?, ?, ?)
        """,
        (trial_id, grader_name, passed, score, json.dumps(details)),
    )
    conn.commit()


def get_grader_results(conn: sqlite3.Connection, run_id: int) -> list[dict[str, Any]]:
    """Extra grader results for every trial of a run."""
    cursor = conn.execute(
        """
        SELECT g.trial_id, t.agent_name, g.grader_name, g.score, g.details
        FROM grader_results g JOIN trials t ON t.id = g.trial_id
        WHERE t.run_id = ?
        """,
        (run_id,),
    )
    return [
        {
            "trial_id": row[0],
            "agent": row[1],
            "grader": row[2],
            "score": row[3],
            "details": json.loads(row[4] or "{}"),
        }
        for row in cursor.fetchall()
    ]


def get_completed_trials(
    conn: sqlite3.Connection,
    run_id: int,
) -> list[tuple[str, str, int]]:
    """Get completed trials for a run. Returns list of (task_id, agent_name, trial_index)."""
    cursor = conn.execute(
        """
        SELECT task_id, agent_name, trial_index
        FROM trials
        WHERE run_id = ? AND status = 'completed'
        """,
        (run_id,),
    )
    return [(row[0], row[1], row[2]) for row in cursor.fetchall()]


def find_matching_run(
    conn: sqlite3.Connection,
    agent_configs: list[dict[str, Any]],
    task_dir: str,
    sandbox_type: str,
    num_trials: int,
    max_cost: float | None,
) -> int | None:
    """Find an existing run with matching parameters for resume.

    Returns the run_id if found, None otherwise.
    """
    cursor = conn.execute(
        """
        SELECT id FROM runs
        WHERE agent_configs = ? AND task_dir = ? AND sandbox_type = ?
          AND num_trials = ? AND (max_cost = ? OR (max_cost IS NULL AND ? IS NULL))
          AND status IN ('running', 'completed')
        ORDER BY id DESC LIMIT 1
        """,
        (
            json.dumps(agent_configs),
            task_dir,
            sandbox_type,
            num_trials,
            max_cost,
            max_cost,
        ),
    )
    row = cursor.fetchone()
    return row[0] if row else None


def get_run_info(conn: sqlite3.Connection, run_id: int) -> RunRecord | None:
    """Get run information by ID."""
    cursor = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,))
    row = cursor.fetchone()
    if not row:
        return None
    return RunRecord(
        id=row["id"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        agent_configs=json.loads(row["agent_configs"]),
        task_dir=row["task_dir"],
        sandbox_type=row["sandbox_type"],
        num_trials=row["num_trials"],
        max_cost=row["max_cost"],
        git_commit=row["git_commit"],
        framework_version=row["framework_version"],
        status=row["status"],
    )


def get_trial_results(conn: sqlite3.Connection, run_id: int) -> list[TrialRecord]:
    """Get all trial results for a run."""
    cursor = conn.execute(
        "SELECT * FROM trials WHERE run_id = ? ORDER BY task_id, agent_name, trial_index",
        (run_id,),
    )
    results = []
    for row in cursor.fetchall():
        results.append(
            TrialRecord(
                id=row["id"],
                run_id=row["run_id"],
                task_id=row["task_id"],
                agent_name=row["agent_name"],
                trial_index=row["trial_index"],
                seed=row["seed"],
                started_at=row["started_at"],
                finished_at=row["finished_at"],
                status=row["status"],
                trajectory_id=row["trajectory_id"],
                total_tokens=row["total_tokens"],
                total_time=row["total_time"],
                cost_usd=row["cost_usd"],
                error_type=row["error_type"],
                error_message=row["error_message"],
            )
        )
    return results


def get_trial_trajectory(conn: sqlite3.Connection, trial_id: int) -> list[StepRecord]:
    """Get trajectory steps for a trial."""
    cursor = conn.execute(
        "SELECT * FROM trajectory_steps WHERE trial_id = ? ORDER BY step_number",
        (trial_id,),
    )
    steps = []
    for row in cursor.fetchall():
        steps.append(
            StepRecord(
                id=row["id"],
                trial_id=row["trial_id"],
                step_number=row["step_number"],
                tool_name=row["tool_name"],
                tool_input=json.loads(row["tool_input"]),
                observation=row["observation"],
                token_usage=json.loads(row["token_usage"]) if row["token_usage"] else None,
                timestamp=row["timestamp"],
            )
        )
    return steps


def get_agent_run_stats(conn: sqlite3.Connection, run_id: int) -> dict[str, dict[str, Any]]:
    """Get aggregate stats per agent for a run."""
    cursor = conn.execute(
        """
        SELECT agent_name,
               COUNT(*) as total,
               SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) as completed,
               SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) as failed,
               SUM(CASE WHEN status = 'timeout' THEN 1 ELSE 0 END) as timeout,
               SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) as error,
               AVG(total_tokens) as avg_tokens,
               AVG(total_time) as avg_time,
               AVG(cost_usd) as avg_cost
        FROM trials
        WHERE run_id = ?
        GROUP BY agent_name
        """,
        (run_id,),
    )
    stats = {}
    for row in cursor.fetchall():
        stats[row["agent_name"]] = {
            "total": row["total"],
            "completed": row["completed"],
            "failed": row["failed"],
            "timeout": row["timeout"],
            "error": row["error"],
            "avg_tokens": row["avg_tokens"],
            "avg_time": row["avg_time"],
            "avg_cost": row["avg_cost"],
        }
    return stats
