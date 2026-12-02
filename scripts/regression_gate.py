#!/usr/bin/env python
"""Regression gate script for AgentEval.

Compares a new evaluation run against a baseline and fails if success rate
drops more than the specified threshold.
"""

import argparse
import sqlite3
import sys
from pathlib import Path

# Force UTF-8 output for Windows compatibility
if sys.platform == "win32":
    import io

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from agenteval.metrics import compute_run_metrics
from agenteval.storage.queries import get_run_info, get_trial_results

# Use ASCII-safe messages for Windows compatibility
PASS_SYMBOL = "[PASS]"
WARN_SYMBOL = "[WARN]"
FAIL_SYMBOL = "[FAIL]"


def load_run_metrics(db_path: str, run_id: int):
    """Load and compute metrics for a run."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    run_record = get_run_info(conn, run_id)
    if not run_record:
        conn.close()
        raise ValueError(f"Run {run_id} not found in {db_path}")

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

    trial_records = get_trial_results(conn, run_id)
    trial_results = []
    for t in trial_records:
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
            }
        )

    # Get task info
    import sys as sys_mod

    sys_mod.path.insert(0, str(Path(db_path).parent))
    from agenteval.tasks import load_tasks

    tasks = load_tasks(Path(run_record.task_dir))
    task_info = {}
    for task in tasks:
        task_info[task.id] = {
            "category": task.category,
            "difficulty": task.difficulty,
            "description": task.description,
        }

    conn.close()

    agents = list({t["agent_name"] for t in trial_results})
    n_trials = run_info["num_trials"]

    metrics = compute_run_metrics(
        run_id=run_id,
        all_trial_results=trial_results,
        task_info=task_info,
        n_trials_per_task=n_trials,
        agents=agents,
        compute_cis=True,
        ci_confidence=0.95,
        ci_resamples=500,
        random_seed=42,
    )
    return metrics, run_info


def compare_runs(
    current_metrics, baseline_metrics, threshold: float = 0.05
) -> tuple[bool, list[str]]:
    """Compare current metrics against baseline.

    Returns (passed, messages).
    """
    messages = []
    passed = True

    # Compare per-agent pass@1
    for agent_name, current_agent in current_metrics.agents.items():
        baseline_agent = baseline_metrics.agents.get(agent_name)
        if not baseline_agent:
            messages.append(
                f"{WARN_SYMBOL}  Agent '{agent_name}' not found in baseline - skipping comparison"
            )
            continue

        current_pass1 = current_agent.pass_at_1
        baseline_pass1 = baseline_agent.pass_at_1
        diff = current_pass1 - baseline_pass1

        if diff < -threshold:
            passed = False
            messages.append(
                f"{FAIL_SYMBOL} REGRESSION: {agent_name} pass@1 dropped from {baseline_pass1:.1%} "
                f"to {current_pass1:.1%} (diff: {diff:.1%}, threshold: {threshold:.1%})"
            )
        elif diff < 0:
            messages.append(
                f"{WARN_SYMBOL}  {agent_name} pass@1 slightly decreased: "
                f"{baseline_pass1:.1%} -> {current_pass1:.1%} "
                f"(diff: {diff:.1%}, within threshold)"
            )
        else:
            messages.append(
                f"{PASS_SYMBOL} {agent_name} pass@1 improved or stable: "
                f"{baseline_pass1:.1%} -> {current_pass1:.1%} "
                f"(diff: {diff:.1%})"
            )

    # Compare overall run metrics
    current_total = sum(a.n_trials_total for a in current_metrics.agents.values())
    current_success = sum(a.n_success_total for a in current_metrics.agents.values())
    baseline_total = sum(a.n_trials_total for a in baseline_metrics.agents.values())
    baseline_success = sum(a.n_success_total for a in baseline_metrics.agents.values())

    if current_total > 0 and baseline_total > 0:
        current_overall = current_success / current_total
        baseline_overall = baseline_success / baseline_total
        overall_diff = current_overall - baseline_overall

        if overall_diff < -threshold:
            passed = False
            messages.append(
                f"{FAIL_SYMBOL} REGRESSION: Overall pass@1 dropped from {baseline_overall:.1%} "
                f"to {current_overall:.1%} (diff: {overall_diff:.1%}, threshold: {threshold:.1%})"
            )
        else:
            messages.append(
                f"{PASS_SYMBOL} Overall pass@1: {baseline_overall:.1%} -> {current_overall:.1%} "
                f"(diff: {overall_diff:.1%})"
            )

    # Compare cost efficiency
    for agent_name, current_agent in current_metrics.agents.items():
        baseline_agent = baseline_metrics.agents.get(agent_name)
        if not baseline_agent:
            continue

        if (
            current_agent.cost_per_success is not None
            and baseline_agent.cost_per_success is not None
            and baseline_agent.cost_per_success > 0
        ):
            cost_ratio = current_agent.cost_per_success / baseline_agent.cost_per_success
            if cost_ratio > 1.5:  # Cost increased by more than 50%
                messages.append(
                    f"{WARN_SYMBOL}  {agent_name} cost per success increased by {cost_ratio:.1f}x "
                    f"(${baseline_agent.cost_per_success:.6f} "
                    f"-> ${current_agent.cost_per_success:.6f})"
                )

    return passed, messages


def main():
    parser = argparse.ArgumentParser(description="Regression gate for AgentEval")
    parser.add_argument("--current", required=True, help="Path to current results database")
    parser.add_argument("--baseline", required=True, help="Path to baseline results database")
    parser.add_argument(
        "--current-run", type=int, help="Run ID in current database (default: latest)"
    )
    parser.add_argument(
        "--baseline-run", type=int, help="Run ID in baseline database (default: latest)"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.05, help="Regression threshold (default: 0.05)"
    )
    parser.add_argument(
        "--fail-on-missing-baseline",
        action="store_true",
        help="Fail if baseline doesn't exist (default: warn and pass)",
    )

    args = parser.parse_args()

    current_db = Path(args.current)
    baseline_db = Path(args.baseline)

    if not current_db.exists():
        print(f"{FAIL_SYMBOL} Current database not found: {current_db}")
        return 1

    if not baseline_db.exists():
        if args.fail_on_missing_baseline:
            print(f"{FAIL_SYMBOL} Baseline database not found: {baseline_db}")
            return 1
        else:
            print(
                f"{WARN_SYMBOL}  Baseline database not found: {baseline_db} "
                f"- skipping regression check"
            )
            return 0

    try:
        # Load current metrics
        print(f"Loading current run from {current_db}...")
        if args.current_run:
            current_metrics, current_info = load_run_metrics(str(current_db), args.current_run)
        else:
            # Get latest run
            conn = sqlite3.connect(str(current_db))
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("SELECT MAX(id) as max_id FROM runs")
            row = cursor.fetchone()
            conn.close()
            if not row or row["max_id"] is None:
                print(f"{FAIL_SYMBOL} No runs found in current database")
                return 1
            current_metrics, current_info = load_run_metrics(str(current_db), row["max_id"])

        # Load baseline metrics
        print(f"Loading baseline run from {baseline_db}...")
        if args.baseline_run:
            baseline_metrics, baseline_info = load_run_metrics(str(baseline_db), args.baseline_run)
        else:
            conn = sqlite3.connect(str(baseline_db))
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("SELECT MAX(id) as max_id FROM runs")
            row = cursor.fetchone()
            conn.close()
            if not row or row["max_id"] is None:
                print(f"{FAIL_SYMBOL} No runs found in baseline database")
                return 1
            baseline_metrics, baseline_info = load_run_metrics(str(baseline_db), row["max_id"])

        print(f"\nComparing run {current_info['id']} (current) vs {baseline_info['id']} (baseline)")
        print(f"Threshold: {args.threshold:.1%}\n")

        passed, messages = compare_runs(current_metrics, baseline_metrics, args.threshold)

        for msg in messages:
            print(msg)

        print()
        if passed:
            print(f"{PASS_SYMBOL} REGRESSION GATE PASSED")
            return 0
        else:
            print(f"{FAIL_SYMBOL} REGRESSION GATE FAILED")
            return 1

    except Exception as e:
        print(f"{FAIL_SYMBOL} Error: {e}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
