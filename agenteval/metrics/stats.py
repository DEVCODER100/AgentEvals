"""High-level metrics computation from trial data."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from agenteval.metrics.core import (
    BootstrapResult,
    compute_bootstrap_ci,
    compute_paired_bootstrap_ci,
    mean_statistic,
    pass_rate_statistic,
)


@dataclass
class TaskMetrics:
    """Metrics for a single task across all agents and trials."""

    task_id: str
    category: str
    difficulty: str
    n_trials_per_agent: int
    agents: dict[str, "AgentTaskMetrics"]


@dataclass
class AgentTaskMetrics:
    """Metrics for one agent on one task."""

    agent_name: str
    task_id: str
    n_trials: int
    n_success: int
    pass_at_1: float
    pass_at_k: float
    mean_steps: float
    median_steps: float
    mean_latency: float
    median_latency: float
    mean_tokens: float
    median_tokens: float
    mean_cost: float
    median_cost: float
    failure_types: dict[str, int]


@dataclass
class AgentMetrics:
    """Aggregate metrics for one agent across all tasks."""

    agent_name: str
    n_tasks: int
    n_trials_total: int
    n_success_total: int
    pass_at_1: float
    pass_at_1_ci: BootstrapResult | None
    pass_at_k: float
    pass_at_k_ci: BootstrapResult | None
    mean_steps: float
    median_steps: float
    mean_latency: float
    median_latency: float
    mean_tokens: float
    median_tokens: float
    mean_cost: float
    median_cost: float
    cost_per_success: float
    failure_type_distribution: dict[str, int]
    task_metrics: dict[str, AgentTaskMetrics]


@dataclass
class RunMetrics:
    """Aggregate metrics for an entire evaluation run."""

    run_id: int
    agents: dict[str, AgentMetrics]
    n_tasks: int
    n_agents: int
    n_trials_per_task: int
    category_breakdown: dict[str, dict[str, float]]  # category -> {pass_at_1, pass_at_k}
    difficulty_breakdown: dict[str, dict[str, float]]  # difficulty -> {pass_at_1, pass_at_k}
    paired_comparisons: dict[tuple[str, str], BootstrapResult]  # (agent_a, agent_b) -> CI for diff


def compute_task_metrics(
    task_id: str,
    category: str,
    difficulty: str,
    trial_results: list[dict[str, Any]],
    n_trials_per_agent: int,
) -> TaskMetrics:
    """
    Compute metrics for a single task.

    Args:
        task_id: Task identifier
        category: Task category
        difficulty: Task difficulty
        trial_results: List of trial result dicts with keys:
            - agent_name, trial_index, success, steps_taken, total_time, total_tokens,
            cost_usd, error_type
        n_trials_per_agent: Number of trials per agent for this task

    Returns:
        TaskMetrics object
    """
    # Group by agent
    agents_data: dict[str, list[dict[str, Any]]] = {}
    for trial in trial_results:
        agent = trial["agent_name"]
        if agent not in agents_data:
            agents_data[agent] = []
        agents_data[agent].append(trial)

    agent_metrics = {}
    for agent_name, trials in agents_data.items():
        # Sort by trial_index to ensure consistent ordering
        trials_sorted = sorted(trials, key=lambda t: t["trial_index"])

        successes = [t["success"] for t in trials_sorted]
        steps = [t["steps_taken"] for t in trials_sorted]
        latencies = [t["total_time"] for t in trials_sorted if t["total_time"] is not None]
        tokens = [t["total_tokens"] for t in trials_sorted if t["total_tokens"] is not None]
        costs = [t["cost_usd"] for t in trials_sorted if t["cost_usd"] is not None]

        n_trials = len(trials_sorted)
        n_success = sum(successes)

        # Failure type distribution
        failure_types: dict[str, int] = {}
        for t in trials_sorted:
            if not t["success"]:
                err_type = t.get("error_type") or "unknown"
                failure_types[err_type] = failure_types.get(err_type, 0) + 1

        # pass@k
        pass_at_k = _compute_pass_at_k_for_agent(successes, n_trials_per_agent)

        agent_metrics[agent_name] = AgentTaskMetrics(
            agent_name=agent_name,
            task_id=task_id,
            n_trials=n_trials,
            n_success=n_success,
            pass_at_1=n_success / n_trials if n_trials > 0 else 0.0,
            pass_at_k=pass_at_k,
            mean_steps=float(np.mean(steps)) if steps else 0.0,
            median_steps=float(np.median(steps)) if steps else 0.0,
            mean_latency=float(np.mean(latencies)) if latencies else 0.0,
            median_latency=float(np.median(latencies)) if latencies else 0.0,
            mean_tokens=float(np.mean(tokens)) if tokens else 0.0,
            median_tokens=float(np.median(tokens)) if tokens else 0.0,
            mean_cost=float(np.mean(costs)) if costs else 0.0,
            median_cost=float(np.median(costs)) if costs else 0.0,
            failure_types=failure_types,
        )

    return TaskMetrics(
        task_id=task_id,
        category=category,
        difficulty=difficulty,
        n_trials_per_agent=n_trials_per_agent,
        agents=agent_metrics,
    )


def _compute_pass_at_k_for_agent(successes: list[bool], k: int) -> float:
    """Compute pass^k for a single agent's trials on one task."""
    if k <= 0 or len(successes) < k:
        return 0.0
    # For a single task, we just check if ALL k trials succeeded
    return 1.0 if all(successes[:k]) else 0.0


def compute_agent_metrics(
    agent_name: str,
    all_trial_results: list[dict[str, Any]],
    n_trials_per_task: int,
    compute_cis: bool = True,
    ci_confidence: float = 0.95,
    ci_resamples: int = 10000,
    random_seed: int | None = 42,
) -> AgentMetrics:
    """
    Compute aggregate metrics for one agent across all tasks.

    Args:
        agent_name: Name of the agent
        all_trial_results: All trial results for this agent
        n_trials_per_task: Number of trials per task
        compute_cis: Whether to compute bootstrap confidence intervals
        ci_confidence: Confidence level for CIs
        ci_resamples: Number of bootstrap resamples
        random_seed: Random seed for reproducibility

    Returns:
        AgentMetrics object
    """
    if not all_trial_results:
        return AgentMetrics(
            agent_name=agent_name,
            n_tasks=0,
            n_trials_total=0,
            n_success_total=0,
            pass_at_1=0.0,
            pass_at_1_ci=None,
            pass_at_k=0.0,
            pass_at_k_ci=None,
            mean_steps=0.0,
            median_steps=0.0,
            mean_latency=0.0,
            median_latency=0.0,
            mean_tokens=0.0,
            median_tokens=0.0,
            mean_cost=0.0,
            median_cost=0.0,
            cost_per_success=0.0,
            failure_type_distribution={},
            task_metrics={},
        )

    # Group by task
    task_data: dict[str, list[dict[str, Any]]] = {}
    for trial in all_trial_results:
        task_id = trial["task_id"]
        if task_id not in task_data:
            task_data[task_id] = []
        task_data[task_id].append(trial)

    # Compute per-task metrics
    task_metrics = {}
    all_successes = []
    all_steps = []
    all_latencies = []
    all_tokens = []
    all_costs = []
    failure_types_total: dict[str, int] = {}

    for task_id, trials in task_data.items():
        trials_sorted = sorted(trials, key=lambda t: t["trial_index"])
        successes = [t["success"] for t in trials_sorted]
        steps = [t["steps_taken"] for t in trials_sorted]
        latencies = [t["total_time"] for t in trials_sorted if t["total_time"] is not None]
        tokens = [t["total_tokens"] for t in trials_sorted if t["total_tokens"] is not None]
        costs = [t["cost_usd"] for t in trials_sorted if t["cost_usd"] is not None]

        all_successes.extend(successes)
        all_steps.extend(steps)
        all_latencies.extend(latencies)
        all_tokens.extend(tokens)
        all_costs.extend(costs)

        n_trials = len(trials_sorted)
        n_success = sum(successes)

        # Failure types
        for t in trials_sorted:
            if not t["success"]:
                err_type = t.get("error_type") or "unknown"
                failure_types_total[err_type] = failure_types_total.get(err_type, 0) + 1

        pass_at_k = 1.0 if all(successes[:n_trials_per_task]) else 0.0

        task_metrics[task_id] = AgentTaskMetrics(
            agent_name=agent_name,
            task_id=task_id,
            n_trials=n_trials,
            n_success=n_success,
            pass_at_1=n_success / n_trials if n_trials > 0 else 0.0,
            pass_at_k=pass_at_k,
            mean_steps=float(np.mean(steps)) if steps else 0.0,
            median_steps=float(np.median(steps)) if steps else 0.0,
            mean_latency=float(np.mean(latencies)) if latencies else 0.0,
            median_latency=float(np.median(latencies)) if latencies else 0.0,
            mean_tokens=float(np.mean(tokens)) if tokens else 0.0,
            median_tokens=float(np.median(tokens)) if tokens else 0.0,
            mean_cost=float(np.mean(costs)) if costs else 0.0,
            median_cost=float(np.median(costs)) if costs else 0.0,
            failure_types={},
        )

    n_tasks = len(task_data)
    n_trials_total = len(all_trial_results)
    n_success_total = sum(all_successes)
    pass_at_1 = n_success_total / n_trials_total if n_trials_total > 0 else 0.0

    # Overall pass^k: fraction of tasks where ALL trials succeeded
    task_pass_k = [m.pass_at_k for m in task_metrics.values()]
    pass_at_k = sum(task_pass_k) / len(task_pass_k) if task_pass_k else 0.0

    # Bootstrap CIs
    pass_at_1_ci = None
    pass_at_k_ci = None

    if compute_cis and n_tasks > 0:
        # For pass@1 CI: resample trials (not tasks)
        pass_at_1_ci = compute_bootstrap_ci(
            [float(s) for s in all_successes],
            pass_rate_statistic,
            confidence_level=ci_confidence,
            n_resamples=ci_resamples,
            random_seed=random_seed,
        )

        # For pass^k CI: resample tasks
        pass_at_k_ci = compute_bootstrap_ci(
            task_pass_k,
            mean_statistic,
            confidence_level=ci_confidence,
            n_resamples=ci_resamples,
            random_seed=random_seed,
        )

    # Cost per successful task
    successful_costs = [c for c, s in zip(all_costs, all_successes, strict=False) if s]
    cost_per_success = float(np.mean(successful_costs)) if successful_costs else 0.0

    return AgentMetrics(
        agent_name=agent_name,
        n_tasks=n_tasks,
        n_trials_total=n_trials_total,
        n_success_total=n_success_total,
        pass_at_1=pass_at_1,
        pass_at_1_ci=pass_at_1_ci,
        pass_at_k=pass_at_k,
        pass_at_k_ci=pass_at_k_ci,
        mean_steps=float(np.mean(all_steps)) if all_steps else 0.0,
        median_steps=float(np.median(all_steps)) if all_steps else 0.0,
        mean_latency=float(np.mean(all_latencies)) if all_latencies else 0.0,
        median_latency=float(np.median(all_latencies)) if all_latencies else 0.0,
        mean_tokens=float(np.mean(all_tokens)) if all_tokens else 0.0,
        median_tokens=float(np.median(all_tokens)) if all_tokens else 0.0,
        mean_cost=float(np.mean(all_costs)) if all_costs else 0.0,
        median_cost=float(np.median(all_costs)) if all_costs else 0.0,
        cost_per_success=cost_per_success,
        failure_type_distribution=failure_types_total,
        task_metrics=task_metrics,
    )


def compute_run_metrics(
    run_id: int,
    all_trial_results: list[dict[str, Any]],
    task_info: dict[str, dict[str, str]],  # task_id -> {category, difficulty}
    n_trials_per_task: int,
    agents: list[str],
    compute_cis: bool = True,
    ci_confidence: float = 0.95,
    ci_resamples: int = 10000,
    random_seed: int | None = 42,
) -> RunMetrics:
    """
    Compute aggregate metrics for an entire evaluation run.

    Args:
        run_id: Run identifier
        all_trial_results: All trial results for this run
        task_info: Mapping task_id -> {category, difficulty}
        n_trials_per_task: Number of trials per task
        agents: List of agent names in this run
        compute_cis: Whether to compute bootstrap CIs
        ci_confidence: Confidence level for CIs
        ci_resamples: Number of bootstrap resamples
        random_seed: Random seed for reproducibility

    Returns:
        RunMetrics object
    """
    # Group by agent
    agent_results: dict[str, list[dict[str, Any]]] = {}
    for trial in all_trial_results:
        agent = trial["agent_name"]
        if agent not in agent_results:
            agent_results[agent] = []
        agent_results[agent].append(trial)

    # Compute metrics per agent
    agent_metrics = {}
    for agent_name in agents:
        if agent_name in agent_results:
            agent_metrics[agent_name] = compute_agent_metrics(
                agent_name,
                agent_results[agent_name],
                n_trials_per_task,
                compute_cis=compute_cis,
                ci_confidence=ci_confidence,
                ci_resamples=ci_resamples,
                random_seed=random_seed,
            )
        else:
            # Agent had no results
            agent_metrics[agent_name] = AgentMetrics(
                agent_name=agent_name,
                n_tasks=0,
                n_trials_total=0,
                n_success_total=0,
                pass_at_1=0.0,
                pass_at_1_ci=None,
                pass_at_k=0.0,
                pass_at_k_ci=None,
                mean_steps=0.0,
                median_steps=0.0,
                mean_latency=0.0,
                median_latency=0.0,
                mean_tokens=0.0,
                median_tokens=0.0,
                mean_cost=0.0,
                median_cost=0.0,
                cost_per_success=0.0,
                failure_type_distribution={},
                task_metrics={},
            )

    # Category breakdown
    category_breakdown = _compute_category_breakdown(
        all_trial_results, task_info, n_trials_per_task
    )

    # Difficulty breakdown
    difficulty_breakdown = _compute_difficulty_breakdown(
        all_trial_results, task_info, n_trials_per_task
    )

    # Paired comparisons
    paired_comparisons = {}
    if len(agents) >= 2:
        for i, agent_a in enumerate(agents):
            for agent_b in agents[i + 1 :]:
                if agent_a in agent_metrics and agent_b in agent_metrics:
                    # Get per-task pass@k for both agents (for paired comparison)
                    tasks_a = agent_metrics[agent_a].task_metrics
                    tasks_b = agent_metrics[agent_b].task_metrics
                    common_tasks = set(tasks_a.keys()) & set(tasks_b.keys())
                    if common_tasks:
                        pass_k_a = [tasks_a[t].pass_at_k for t in common_tasks]
                        pass_k_b = [tasks_b[t].pass_at_k for t in common_tasks]
                        ci = compute_paired_bootstrap_ci(
                            pass_k_a,
                            pass_k_b,
                            statistic=mean_statistic,
                            confidence_level=ci_confidence,
                            n_resamples=ci_resamples,
                            random_seed=random_seed,
                        )
                        paired_comparisons[(agent_a, agent_b)] = ci

    return RunMetrics(
        run_id=run_id,
        agents=agent_metrics,
        n_tasks=len(task_info),
        n_agents=len(agents),
        n_trials_per_task=n_trials_per_task,
        category_breakdown=category_breakdown,
        difficulty_breakdown=difficulty_breakdown,
        paired_comparisons=paired_comparisons,
    )


def _compute_category_breakdown(
    all_trial_results: list[dict[str, Any]],
    task_info: dict[str, dict[str, str]],
    n_trials_per_task: int,
) -> dict[str, dict[str, float]]:
    """Compute pass@1 and pass^k per category."""
    category_data: dict[str, list[dict[str, Any]]] = {}
    for trial in all_trial_results:
        task_id = trial["task_id"]
        if task_id in task_info:
            category = task_info[task_id].get("category", "unknown")
            if category not in category_data:
                category_data[category] = []
            category_data[category].append(trial)

    breakdown = {}
    for category, trials in category_data.items():
        # Group by task
        task_trials: dict[str, list[dict[str, Any]]] = {}
        for t in trials:
            task_id = t["task_id"]
            if task_id not in task_trials:
                task_trials[task_id] = []
            task_trials[task_id].append(t)

        # pass@1
        all_successes = [t["success"] for t in trials]
        pass_at_1 = sum(all_successes) / len(all_successes) if all_successes else 0.0

        # pass^k
        task_pass_k = []
        for task_t in task_trials.values():
            sorted_t = sorted(task_t, key=lambda x: x["trial_index"])
            successes = [x["success"] for x in sorted_t]
            task_pass_k.append(1.0 if all(successes[:n_trials_per_task]) else 0.0)
        pass_at_k = sum(task_pass_k) / len(task_pass_k) if task_pass_k else 0.0

        breakdown[category] = {"pass_at_1": pass_at_1, "pass_at_k": pass_at_k}

    return breakdown


def _compute_difficulty_breakdown(
    all_trial_results: list[dict[str, Any]],
    task_info: dict[str, dict[str, str]],
    n_trials_per_task: int,
) -> dict[str, dict[str, float]]:
    """Compute pass@1 and pass^k per difficulty."""
    difficulty_data: dict[str, list[dict[str, Any]]] = {}
    for trial in all_trial_results:
        task_id = trial["task_id"]
        if task_id in task_info:
            difficulty = task_info[task_id].get("difficulty", "unknown")
            if difficulty not in difficulty_data:
                difficulty_data[difficulty] = []
            difficulty_data[difficulty].append(trial)

    breakdown = {}
    for difficulty, trials in difficulty_data.items():
        # Group by task
        task_trials: dict[str, list[dict[str, Any]]] = {}
        for t in trials:
            task_id = t["task_id"]
            if task_id not in task_trials:
                task_trials[task_id] = []
            task_trials[task_id].append(t)

        # pass@1
        all_successes = [t["success"] for t in trials]
        pass_at_1 = sum(all_successes) / len(all_successes) if all_successes else 0.0

        # pass^k
        task_pass_k = []
        for task_t in task_trials.values():
            sorted_t = sorted(task_t, key=lambda x: x["trial_index"])
            successes = [x["success"] for x in sorted_t]
            task_pass_k.append(1.0 if all(successes[:n_trials_per_task]) else 0.0)
        pass_at_k = sum(task_pass_k) / len(task_pass_k) if task_pass_k else 0.0

        breakdown[difficulty] = {"pass_at_1": pass_at_1, "pass_at_k": pass_at_k}

    return breakdown
