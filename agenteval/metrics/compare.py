"""Before/after comparison of two runs, and the rule the regression gate applies.

Tasks are paired: each task's pass rate "after" is compared with the same task
"before". That removes the noise of some tasks simply being harder than others.
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from agenteval.storage import get_db_connection
from agenteval.storage.queries import get_run_info, get_trial_results

RESAMPLES = 10000
# Absorbs floating point error, so a drop of exactly the threshold does not fail.
TOLERANCE = 1e-9


@dataclass
class AgentComparison:
    """How one agent changed between two runs."""

    agent: str
    tasks_compared: int
    before: float
    after: float
    change: float
    low: float | None  # 95% range of the change; None with fewer than 2 tasks
    high: float | None
    better: list[str] = field(default_factory=list)
    worse: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)  # in "before" but not in "after"
    verdict: str = ""


@dataclass
class Comparison:
    """The result of comparing two runs."""

    threshold: float
    passed: bool
    failures: list[str]
    agents: list[AgentComparison]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def pass_rates(db_path: str | Path, run_id: int) -> dict[str, dict[str, float]]:
    """{agent: {task: share of trials passed}}. Unfinished trials count as not passed."""
    if not Path(db_path).exists():
        raise ValueError(f"No results file at {db_path}")
    conn = get_db_connection(db_path)
    try:
        if get_run_info(conn, run_id) is None:
            raise ValueError(f"Run {run_id} was not found in {db_path}")
        trials = get_trial_results(conn, run_id)
    finally:
        conn.close()
    if not trials:
        raise ValueError(f"Run {run_id} in {db_path} has no trials")
    outcomes: dict[str, dict[str, list[bool]]] = {}
    for t in trials:
        outcomes.setdefault(t.agent_name, {}).setdefault(t.task_id, []).append(
            t.status == "completed"
        )
    return {
        agent: {task: sum(r) / len(r) for task, r in tasks.items()}
        for agent, tasks in outcomes.items()
    }


def bootstrap_range(differences: list[float], seed: int = 42) -> tuple[float, float] | None:
    """95% range of the mean per-task change, by resampling tasks with replacement."""
    if len(differences) < 2:
        return None
    values = np.asarray(differences, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(values), (RESAMPLES, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def _verdict(change: float, spread: tuple[float, float] | None) -> str:
    if spread is None:
        return "Too few tasks to judge how certain this is"
    if abs(change) < TOLERANCE and spread == (0.0, 0.0):
        return "No change on any task"
    if spread[0] > 0:
        return "Clear improvement"
    if spread[1] < 0:
        return "Clear drop"
    return "Not enough evidence of a real change"


def _compare_agent(
    agent: str, before: dict[str, float], after: dict[str, float]
) -> AgentComparison:
    shared = sorted(before.keys() & after.keys())
    missing = sorted(before.keys() - after.keys())
    if not shared:
        return AgentComparison(
            agent, 0, 0.0, 0.0, 0.0, None, None, missing=missing, verdict="Nothing to compare"
        )
    differences = [after[t] - before[t] for t in shared]
    spread = bootstrap_range(differences)
    change = sum(differences) / len(shared)
    return AgentComparison(
        agent=agent,
        tasks_compared=len(shared),
        before=sum(before[t] for t in shared) / len(shared),
        after=sum(after[t] for t in shared) / len(shared),
        change=change,
        low=spread[0] if spread else None,
        high=spread[1] if spread else None,
        better=[t for t in shared if after[t] > before[t]],
        worse=[t for t in shared if after[t] < before[t]],
        missing=missing,
        verdict=_verdict(change, spread),
    )


def compare_runs(
    before_db: str | Path,
    before_run: int,
    after_db: str | Path,
    after_run: int,
    threshold: float = 0.05,
) -> Comparison:
    """Compare two runs. The gate fails on any drop beyond the threshold.

    It also fails when an agent or task from "before" is missing, because leaving
    out hard tasks must not make a score look better.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("The threshold is a fraction from 0 to 1 (0.05 means 5 points)")
    before = pass_rates(before_db, before_run)
    after = pass_rates(after_db, after_run)
    agents = [_compare_agent(a, before[a], after.get(a, {})) for a in sorted(before)]

    failures = []
    for result in agents:
        if result.missing:
            failures.append(
                f"{result.agent}: tasks missing from the new run: {', '.join(result.missing)}"
            )
        if result.tasks_compared and -result.change > threshold + TOLERANCE:
            failures.append(
                f"{result.agent}: pass rate dropped {-result.change * 100:.1f} points "
                f"(allowed: {threshold * 100:.1f})"
            )
    return Comparison(threshold, not failures, failures, agents)


def describe(result: AgentComparison) -> str:
    """One plain sentence about an agent's change."""
    if not result.tasks_compared:
        return f"{result.agent}: nothing to compare."
    spread = ""
    if result.low is not None and result.high is not None:
        spread = f", 95% range {result.low * 100:+.1f} to {result.high * 100:+.1f}"
    return (
        f"{result.agent}: {result.before:.0%} -> {result.after:.0%} on "
        f"{result.tasks_compared} shared tasks ({result.change * 100:+.1f} points{spread}). "
        f"{result.verdict}."
    )
