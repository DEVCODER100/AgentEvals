"""Core metrics computation: pass@k, bootstrap CIs, paired comparisons."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass
class BootstrapResult:
    """Result of bootstrap confidence interval computation."""

    point_estimate: float
    ci_lower: float
    ci_upper: float
    confidence_level: float
    n_resamples: int


def compute_pass_at_k(
    successes: list[bool],
    k: int,
) -> float:
    """
    Compute pass^k: fraction of tasks where ALL k trials succeeded.

    This measures consistency - the probability that an agent solves a task
    reliably across k independent runs.

    Args:
        successes: List of boolean success indicators for all trials
        k: Number of trials per task (pass^k requires all k to pass)

    Returns:
        Fraction of tasks solved in all k trials (0.0 to 1.0)
    """
    if k <= 0:
        raise ValueError("k must be positive")

    # Group trials by task (assuming they're ordered by task)
    # We need task_id grouping, but this function only takes a flat list.
    # The actual grouping happens in compute_task_metrics.
    # This function assumes successes is already grouped by task.

    n_tasks = len(successes) // k
    if n_tasks == 0:
        return 0.0

    passed_all = 0
    for i in range(n_tasks):
        task_successes = successes[i * k : (i + 1) * k]
        if len(task_successes) == k and all(task_successes):
            passed_all += 1

    return passed_all / n_tasks


def compute_bootstrap_ci(
    data: list[float],
    statistic: Callable[[list[float]], float],
    confidence_level: float = 0.95,
    n_resamples: int = 10000,
    random_seed: int | None = None,
) -> BootstrapResult:
    """
    Compute bootstrap confidence interval for a statistic.

    Args:
        data: List of observations
        statistic: Function that computes the statistic from a sample
        confidence_level: Confidence level (e.g., 0.95 for 95% CI)
        n_resamples: Number of bootstrap resamples
        random_seed: Random seed for reproducibility

    Returns:
        BootstrapResult with point estimate and CI bounds
    """
    if not data:
        raise ValueError("Data cannot be empty")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    if not (0 < confidence_level < 1):
        raise ValueError("confidence_level must be in (0, 1)")

    rng = np.random.default_rng(random_seed)
    n = len(data)
    data_array = np.array(data)

    # Point estimate on original data
    point_estimate = statistic(data)

    # Bootstrap resampling
    bootstrap_stats = []
    for _ in range(n_resamples):
        # Sample with replacement
        indices = rng.integers(0, n, size=n)
        resample = data_array[indices]
        bootstrap_stats.append(statistic(resample.tolist()))

    # Percentile CI
    alpha = (1 - confidence_level) / 2
    ci_lower = np.percentile(bootstrap_stats, alpha * 100)
    ci_upper = np.percentile(bootstrap_stats, (1 - alpha) * 100)

    return BootstrapResult(
        point_estimate=point_estimate,
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        confidence_level=confidence_level,
        n_resamples=n_resamples,
    )


def compute_paired_bootstrap_ci(
    data_a: list[float],
    data_b: list[float],
    statistic: Callable[[list[float]], float] = np.mean,
    confidence_level: float = 0.95,
    n_resamples: int = 10000,
    random_seed: int | None = None,
) -> BootstrapResult:
    """
    Compute paired bootstrap CI for the difference between two agents.

    This properly accounts for the correlation between paired observations
    (same tasks evaluated by both agents).

    Args:
        data_a: Scores for agent A (one per task)
        data_b: Scores for agent B (one per task, same order)
        statistic: Statistic to compute (default: mean)
        confidence_level: Confidence level
        n_resamples: Number of bootstrap resamples
        random_seed: Random seed for reproducibility

    Returns:
        BootstrapResult for the difference (A - B)
    """
    if len(data_a) != len(data_b):
        raise ValueError("data_a and data_b must have the same length")
    if not data_a:
        raise ValueError("Data cannot be empty")

    rng = np.random.default_rng(random_seed)
    n = len(data_a)

    # Point estimate of difference
    point_estimate = statistic(data_a) - statistic(data_b)

    # Paired bootstrap: resample task indices together
    diffs = []
    for _ in range(n_resamples):
        indices = rng.integers(0, n, size=n)
        sample_a = [data_a[i] for i in indices]
        sample_b = [data_b[i] for i in indices]
        diffs.append(statistic(sample_a) - statistic(sample_b))

    alpha = (1 - confidence_level) / 2
    ci_lower = np.percentile(diffs, alpha * 100)
    ci_upper = np.percentile(diffs, (1 - alpha) * 100)

    return BootstrapResult(
        point_estimate=point_estimate,
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        confidence_level=confidence_level,
        n_resamples=n_resamples,
    )


def mean_statistic(data: list[float]) -> float:
    """Compute mean of data."""
    return float(np.mean(data)) if data else 0.0


def median_statistic(data: list[float]) -> float:
    """Compute median of data."""
    return float(np.median(data)) if data else 0.0


def pass_rate_statistic(data: list[float]) -> float:
    """Compute pass rate (mean of 0/1 data; bools are accepted since True == 1)."""
    return sum(data) / len(data) if data else 0.0


def pass_at_k_statistic(data: list[bool], k: int) -> float:
    """Compute pass^k for boolean data grouped by task."""
    return compute_pass_at_k(data, k)
