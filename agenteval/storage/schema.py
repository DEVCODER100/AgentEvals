"""SQLite schema for AgentEval results."""

import sqlite3
from pathlib import Path


def init_db(db_path: str | Path) -> sqlite3.Connection:
    """Initialize the database schema.

    Args:
        db_path: Path to SQLite database file.

    Returns:
        SQLite connection with row_factory set to sqlite3.Row.
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    # Enable WAL mode for better concurrency
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")

    # Runs table: one row per evaluation run
    conn.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT NOT NULL,
            finished_at TEXT,
            agent_configs TEXT NOT NULL,  -- JSON array of agent configs
            task_dir TEXT NOT NULL,
            sandbox_type TEXT NOT NULL,
            num_trials INTEGER NOT NULL,
            max_cost REAL,
            git_commit TEXT,
            framework_version TEXT,
            status TEXT NOT NULL DEFAULT 'running'  -- running, completed, interrupted
        )
    """)

    # Trials table: one row per (task, agent, trial) combination
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trials (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            task_id TEXT NOT NULL,
            agent_name TEXT NOT NULL,
            trial_index INTEGER NOT NULL,
            seed INTEGER NOT NULL,
            started_at TEXT NOT NULL,
            finished_at TEXT,
            -- pending, running, completed, failed, timeout, error
            status TEXT NOT NULL DEFAULT 'pending',
            trajectory_id INTEGER,
            total_tokens INTEGER,
            total_time REAL,
            cost_usd REAL,
            error_type TEXT,
            error_message TEXT,
            UNIQUE(run_id, task_id, agent_name, trial_index)
        )
    """)

    # Trajectory steps table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trajectory_steps (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trial_id INTEGER NOT NULL REFERENCES trials(id) ON DELETE CASCADE,
            step_number INTEGER NOT NULL,
            tool_name TEXT NOT NULL,
            tool_input TEXT NOT NULL,  -- JSON
            observation TEXT NOT NULL,
            token_usage TEXT,  -- JSON
            timestamp TEXT NOT NULL,
            UNIQUE(trial_id, step_number)
        )
    """)

    # Grader results table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS grader_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trial_id INTEGER NOT NULL REFERENCES trials(id) ON DELETE CASCADE,
            grader_name TEXT NOT NULL,
            passed BOOLEAN NOT NULL,
            score REAL,
            details TEXT,  -- JSON
            UNIQUE(trial_id, grader_name)
        )
    """)

    # Indexes for common queries
    conn.execute("CREATE INDEX IF NOT EXISTS idx_trials_run_id ON trials(run_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_trials_task_agent ON trials(task_id, agent_name)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_steps_trial_id ON trajectory_steps(trial_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_grader_trial_id ON grader_results(trial_id)")

    conn.commit()
    return conn


def get_db_connection(db_path: str | Path) -> sqlite3.Connection:
    """Get a database connection with row_factory set."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn
