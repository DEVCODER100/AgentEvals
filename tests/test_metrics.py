"""Tests for metrics module."""

from agenteval.metrics.core import (
    compute_bootstrap_ci,
    compute_paired_bootstrap_ci,
    compute_pass_at_k,
    mean_statistic,
    median_statistic,
    pass_rate_statistic,
)
from agenteval.metrics.stats import (
    compute_agent_metrics,
    compute_run_metrics,
    compute_task_metrics,
)


def test_compute_pass_at_k():
    """Test pass^k computation."""
    # All trials succeed for all tasks
    successes = [True, True, True, True, True, True]  # 2 tasks, 3 trials each
    assert compute_pass_at_k(successes, 3) == 1.0

    # One task has a failure
    successes = [True, True, True, True, False, True]
    assert compute_pass_at_k(successes, 3) == 0.5  # 1 of 2 tasks passes all 3

    # All fail
    successes = [False, False, False, False, False, False]
    assert compute_pass_at_k(successes, 3) == 0.0

    # k=1 is just pass@1
    successes = [True, False, True, True]
    assert compute_pass_at_k(successes, 1) == 0.75


def test_compute_pass_at_k_edge_cases():
    """Test pass^k edge cases."""
    # Empty data
    assert compute_pass_at_k([], 3) == 0.0

    # Not enough trials
    assert compute_pass_at_k([True, True], 3) == 0.0

    # Invalid k
    try:
        compute_pass_at_k([True], 0)
        raise AssertionError("Should raise ValueError")
    except ValueError:
        pass


def test_mean_statistic():
    """Test mean statistic."""
    assert mean_statistic([1.0, 2.0, 3.0]) == 2.0
    assert mean_statistic([]) == 0.0


def test_median_statistic():
    """Test median statistic."""
    assert median_statistic([1.0, 2.0, 3.0]) == 2.0
    assert median_statistic([1.0, 2.0, 3.0, 4.0]) == 2.5
    assert median_statistic([]) == 0.0


def test_pass_rate_statistic():
    """Test pass rate statistic."""
    assert pass_rate_statistic([True, True, False]) == 2 / 3
    assert pass_rate_statistic([False, False]) == 0.0
    assert pass_rate_statistic([True, True]) == 1.0
    assert pass_rate_statistic([]) == 0.0


def test_compute_bootstrap_ci():
    """Test bootstrap CI computation."""
    data = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = compute_bootstrap_ci(data, mean_statistic, n_resamples=100, random_seed=42)

    assert isinstance(result, object)
    assert result.point_estimate == 3.0
    assert result.confidence_level == 0.95
    assert result.n_resamples == 100
    assert result.ci_lower <= result.point_estimate <= result.ci_upper


def test_compute_bootstrap_ci_custom_confidence():
    """Test bootstrap CI with custom confidence level."""
    data = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = compute_bootstrap_ci(
        data, mean_statistic, confidence_level=0.99, n_resamples=100, random_seed=42
    )
    assert result.confidence_level == 0.99


def test_compute_paired_bootstrap_ci():
    """Test paired bootstrap CI."""
    data_a = [1.0, 2.0, 3.0, 4.0, 5.0]
    data_b = [2.0, 3.0, 4.0, 5.0, 6.0]  # Always 1 higher

    result = compute_paired_bootstrap_ci(data_a, data_b, n_resamples=100, random_seed=42)

    assert result.point_estimate == -1.0  # mean(a) - mean(b) = 3 - 4 = -1
    assert result.ci_lower <= result.point_estimate <= result.ci_upper


def test_compute_paired_bootstrap_ci_mismatched():
    """Test paired bootstrap CI with mismatched lengths."""
    try:
        compute_paired_bootstrap_ci([1.0, 2.0], [1.0, 2.0, 3.0])
        raise AssertionError("Should raise ValueError")
    except ValueError:
        pass


def test_compute_task_metrics():
    """Test task-level metrics computation."""
    trial_results = [
        {
            "agent_name": "agent_a",
            "trial_index": 0,
            "success": True,
            "steps_taken": 5,
            "total_time": 10.0,
            "total_tokens": 100,
            "cost_usd": 0.001,
            "error_type": None,
        },
        {
            "agent_name": "agent_a",
            "trial_index": 1,
            "success": True,
            "steps_taken": 6,
            "total_time": 12.0,
            "total_tokens": 120,
            "cost_usd": 0.0012,
            "error_type": None,
        },
        {
            "agent_name": "agent_a",
            "trial_index": 2,
            "success": False,
            "steps_taken": 10,
            "total_time": 20.0,
            "total_tokens": 200,
            "cost_usd": 0.002,
            "error_type": "step_limit",
        },
        {
            "agent_name": "agent_b",
            "trial_index": 0,
            "success": True,
            "steps_taken": 4,
            "total_time": 8.0,
            "total_tokens": 80,
            "cost_usd": 0.0008,
            "error_type": None,
        },
        {
            "agent_name": "agent_b",
            "trial_index": 1,
            "success": True,
            "steps_taken": 4,
            "total_time": 9.0,
            "total_tokens": 85,
            "cost_usd": 0.0009,
            "error_type": None,
        },
        {
            "agent_name": "agent_b",
            "trial_index": 2,
            "success": True,
            "steps_taken": 5,
            "total_time": 11.0,
            "total_tokens": 110,
            "cost_usd": 0.0011,
            "error_type": None,
        },
    ]

    metrics = compute_task_metrics("task_1", "file_ops", "easy", trial_results, 3)

    assert metrics.task_id == "task_1"
    assert metrics.category == "file_ops"
    assert metrics.difficulty == "easy"
    assert metrics.n_trials_per_agent == 3
    assert "agent_a" in metrics.agents
    assert "agent_b" in metrics.agents

    # Agent A: 2/3 success, pass@1 = 2/3, pass@3 = 0 (not all 3 passed)
    agent_a = metrics.agents["agent_a"]
    assert agent_a.n_trials == 3
    assert agent_a.n_success == 2
    assert abs(agent_a.pass_at_1 - 2 / 3) < 0.001
    assert agent_a.pass_at_k == 0.0  # Not all 3 passed
    assert agent_a.failure_types.get("step_limit") == 1

    # Agent B: 3/3 success
    agent_b = metrics.agents["agent_b"]
    assert agent_b.n_trials == 3
    assert agent_b.n_success == 3
    assert agent_b.pass_at_1 == 1.0
    assert agent_b.pass_at_k == 1.0


def test_compute_agent_metrics():
    """Test agent-level metrics computation."""
    trial_results = [
        {
            "task_id": "task_1",
            "agent_name": "agent_a",
            "trial_index": 0,
            "success": True,
            "steps_taken": 5,
            "total_time": 10.0,
            "total_tokens": 100,
            "cost_usd": 0.001,
            "error_type": None,
        },
        {
            "task_id": "task_1",
            "agent_name": "agent_a",
            "trial_index": 1,
            "success": True,
            "steps_taken": 6,
            "total_time": 12.0,
            "total_tokens": 120,
            "cost_usd": 0.0012,
            "error_type": None,
        },
        {
            "task_id": "task_1",
            "agent_name": "agent_a",
            "trial_index": 2,
            "success": True,
            "steps_taken": 5,
            "total_time": 11.0,
            "total_tokens": 110,
            "cost_usd": 0.0011,
            "error_type": None,
        },
        {
            "task_id": "task_2",
            "agent_name": "agent_a",
            "trial_index": 0,
            "success": False,
            "steps_taken": 10,
            "total_time": 20.0,
            "total_tokens": 200,
            "cost_usd": 0.002,
            "error_type": "step_limit",
        },
        {
            "task_id": "task_2",
            "agent_name": "agent_a",
            "trial_index": 1,
            "success": False,
            "steps_taken": 10,
            "total_time": 22.0,
            "total_tokens": 210,
            "cost_usd": 0.0021,
            "error_type": "step_limit",
        },
        {
            "task_id": "task_2",
            "agent_name": "agent_a",
            "trial_index": 2,
            "success": False,
            "steps_taken": 10,
            "total_time": 21.0,
            "total_tokens": 205,
            "cost_usd": 0.00205,
            "error_type": "step_limit",
        },
    ]

    metrics = compute_agent_metrics("agent_a", trial_results, 3, compute_cis=False)

    assert metrics.agent_name == "agent_a"
    assert metrics.n_tasks == 2
    assert metrics.n_trials_total == 6
    assert metrics.n_success_total == 3
    assert metrics.pass_at_1 == 0.5  # 3/6
    assert metrics.pass_at_k == 0.5  # 1 of 2 tasks passed all 3
    assert metrics.failure_type_distribution.get("step_limit") == 3
    assert len(metrics.task_metrics) == 2


def test_compute_agent_metrics_with_cis():
    """Test agent metrics with bootstrap CIs."""
    trial_results = [
        {
            "task_id": "task_1",
            "agent_name": "agent_a",
            "trial_index": 0,
            "success": True,
            "steps_taken": 5,
            "total_time": 10.0,
            "total_tokens": 100,
            "cost_usd": 0.001,
            "error_type": None,
        },
        {
            "task_id": "task_1",
            "agent_name": "agent_a",
            "trial_index": 1,
            "success": True,
            "steps_taken": 6,
            "total_time": 12.0,
            "total_tokens": 120,
            "cost_usd": 0.0012,
            "error_type": None,
        },
        {
            "task_id": "task_1",
            "agent_name": "agent_a",
            "trial_index": 2,
            "success": True,
            "steps_taken": 5,
            "total_time": 11.0,
            "total_tokens": 110,
            "cost_usd": 0.0011,
            "error_type": None,
        },
        {
            "task_id": "task_2",
            "agent_name": "agent_a",
            "trial_index": 0,
            "success": False,
            "steps_taken": 10,
            "total_time": 20.0,
            "total_tokens": 200,
            "cost_usd": 0.002,
            "error_type": "step_limit",
        },
        {
            "task_id": "task_2",
            "agent_name": "agent_a",
            "trial_index": 1,
            "success": False,
            "steps_taken": 10,
            "total_time": 22.0,
            "total_tokens": 210,
            "cost_usd": 0.0021,
            "error_type": "step_limit",
        },
        {
            "task_id": "task_2",
            "agent_name": "agent_a",
            "trial_index": 2,
            "success": False,
            "steps_taken": 10,
            "total_time": 21.0,
            "total_tokens": 205,
            "cost_usd": 0.00205,
            "error_type": "step_limit",
        },
    ]

    metrics = compute_agent_metrics(
        "agent_a", trial_results, 3, compute_cis=True, ci_resamples=100, random_seed=42
    )

    assert metrics.pass_at_1_ci is not None
    assert metrics.pass_at_k_ci is not None
    assert metrics.pass_at_1_ci.confidence_level == 0.95
    assert metrics.pass_at_k_ci.confidence_level == 0.95


def test_compute_run_metrics():
    """Test run-level metrics computation."""
    trial_results = [
        {
            "task_id": "task_1",
            "agent_name": "agent_a",
            "trial_index": 0,
            "success": True,
            "steps_taken": 5,
            "total_time": 10.0,
            "total_tokens": 100,
            "cost_usd": 0.001,
            "error_type": None,
        },
        {
            "task_id": "task_1",
            "agent_name": "agent_a",
            "trial_index": 1,
            "success": True,
            "steps_taken": 6,
            "total_time": 12.0,
            "total_tokens": 120,
            "cost_usd": 0.0012,
            "error_type": None,
        },
        {
            "task_id": "task_1",
            "agent_name": "agent_a",
            "trial_index": 2,
            "success": True,
            "steps_taken": 5,
            "total_time": 11.0,
            "total_tokens": 110,
            "cost_usd": 0.0011,
            "error_type": None,
        },
        {
            "task_id": "task_1",
            "agent_name": "agent_b",
            "trial_index": 0,
            "success": False,
            "steps_taken": 10,
            "total_time": 20.0,
            "total_tokens": 200,
            "cost_usd": 0.002,
            "error_type": "step_limit",
        },
        {
            "task_id": "task_1",
            "agent_name": "agent_b",
            "trial_index": 1,
            "success": False,
            "steps_taken": 10,
            "total_time": 22.0,
            "total_tokens": 210,
            "cost_usd": 0.0021,
            "error_type": "step_limit",
        },
        {
            "task_id": "task_1",
            "agent_name": "agent_b",
            "trial_index": 2,
            "success": False,
            "steps_taken": 10,
            "total_time": 21.0,
            "total_tokens": 205,
            "cost_usd": 0.00205,
            "error_type": "step_limit",
        },
        {
            "task_id": "task_2",
            "agent_name": "agent_a",
            "trial_index": 0,
            "success": True,
            "steps_taken": 4,
            "total_time": 8.0,
            "total_tokens": 80,
            "cost_usd": 0.0008,
            "error_type": None,
        },
        {
            "task_id": "task_2",
            "agent_name": "agent_a",
            "trial_index": 1,
            "success": True,
            "steps_taken": 4,
            "total_time": 9.0,
            "total_tokens": 85,
            "cost_usd": 0.0009,
            "error_type": None,
        },
        {
            "task_id": "task_2",
            "agent_name": "agent_a",
            "trial_index": 2,
            "success": True,
            "steps_taken": 5,
            "total_time": 11.0,
            "total_tokens": 110,
            "cost_usd": 0.0011,
            "error_type": None,
        },
        {
            "task_id": "task_2",
            "agent_name": "agent_b",
            "trial_index": 0,
            "success": True,
            "steps_taken": 6,
            "total_time": 12.0,
            "total_tokens": 120,
            "cost_usd": 0.0012,
            "error_type": None,
        },
        {
            "task_id": "task_2",
            "agent_name": "agent_b",
            "trial_index": 1,
            "success": True,
            "steps_taken": 6,
            "total_time": 13.0,
            "total_tokens": 125,
            "cost_usd": 0.0013,
            "error_type": None,
        },
        {
            "task_id": "task_2",
            "agent_name": "agent_b",
            "trial_index": 2,
            "success": True,
            "steps_taken": 7,
            "total_time": 14.0,
            "total_tokens": 130,
            "cost_usd": 0.0014,
            "error_type": None,
        },
    ]

    task_info = {
        "task_1": {"category": "file_ops", "difficulty": "easy"},
        "task_2": {"category": "reasoning", "difficulty": "medium"},
    }

    metrics = compute_run_metrics(
        1, trial_results, task_info, 3, ["agent_a", "agent_b"], compute_cis=False
    )

    assert metrics.run_id == 1
    assert metrics.n_tasks == 2
    assert metrics.n_agents == 2
    assert metrics.n_trials_per_task == 3
    assert "agent_a" in metrics.agents
    assert "agent_b" in metrics.agents

    # Agent A: 6/6 success, pass@1 = 1.0, pass@k: task_1 all 3 pass (1.0), task_2 all 3 pass (1.0)
    # => 1.0
    agent_a = metrics.agents["agent_a"]
    assert abs(agent_a.pass_at_1 - 1.0) < 0.001
    assert agent_a.pass_at_k == 1.0

    # Agent B: 3/6 success, pass@1 = 0.5, pass@k: task_1 0/3 pass (0.0), task_2 3/3 pass (1.0) =>
    # 0.5
    agent_b = metrics.agents["agent_b"]
    assert agent_b.pass_at_1 == 0.5
    assert agent_b.pass_at_k == 0.5

    # Category breakdown
    assert "file_ops" in metrics.category_breakdown
    assert "reasoning" in metrics.category_breakdown

    # Difficulty breakdown
    assert "easy" in metrics.difficulty_breakdown
    assert "medium" in metrics.difficulty_breakdown

    # Paired comparison
    assert ("agent_a", "agent_b") in metrics.paired_comparisons


def test_compute_run_metrics_single_agent():
    """Test run metrics with single agent (no paired comparison)."""
    trial_results = [
        {
            "task_id": "task_1",
            "agent_name": "agent_a",
            "trial_index": 0,
            "success": True,
            "steps_taken": 5,
            "total_time": 10.0,
            "total_tokens": 100,
            "cost_usd": 0.001,
            "error_type": None,
        },
        {
            "task_id": "task_1",
            "agent_name": "agent_a",
            "trial_index": 1,
            "success": True,
            "steps_taken": 6,
            "total_time": 12.0,
            "total_tokens": 120,
            "cost_usd": 0.0012,
            "error_type": None,
        },
        {
            "task_id": "task_1",
            "agent_name": "agent_a",
            "trial_index": 2,
            "success": True,
            "steps_taken": 5,
            "total_time": 11.0,
            "total_tokens": 110,
            "cost_usd": 0.0011,
            "error_type": None,
        },
    ]

    task_info = {"task_1": {"category": "file_ops", "difficulty": "easy"}}

    metrics = compute_run_metrics(1, trial_results, task_info, 3, ["agent_a"], compute_cis=False)

    assert len(metrics.paired_comparisons) == 0


def test_cost_per_success():
    """Test cost per successful task computation."""
    trial_results = [
        {
            "task_id": "task_1",
            "agent_name": "agent_a",
            "trial_index": 0,
            "success": True,
            "steps_taken": 5,
            "total_time": 10.0,
            "total_tokens": 100,
            "cost_usd": 0.001,
            "error_type": None,
        },
        {
            "task_id": "task_1",
            "agent_name": "agent_a",
            "trial_index": 1,
            "success": True,
            "steps_taken": 6,
            "total_time": 12.0,
            "total_tokens": 120,
            "cost_usd": 0.0012,
            "error_type": None,
        },
        {
            "task_id": "task_1",
            "agent_name": "agent_a",
            "trial_index": 2,
            "success": True,
            "steps_taken": 5,
            "total_time": 11.0,
            "total_tokens": 110,
            "cost_usd": 0.0011,
            "error_type": None,
        },
        {
            "task_id": "task_2",
            "agent_name": "agent_a",
            "trial_index": 0,
            "success": False,
            "steps_taken": 10,
            "total_time": 20.0,
            "total_tokens": 200,
            "cost_usd": 0.002,
            "error_type": "step_limit",
        },
        {
            "task_id": "task_2",
            "agent_name": "agent_a",
            "trial_index": 1,
            "success": False,
            "steps_taken": 10,
            "total_time": 22.0,
            "total_tokens": 210,
            "cost_usd": 0.0021,
            "error_type": "step_limit",
        },
        {
            "task_id": "task_2",
            "agent_name": "agent_a",
            "trial_index": 2,
            "success": False,
            "steps_taken": 10,
            "total_time": 21.0,
            "total_tokens": 205,
            "cost_usd": 0.00205,
            "error_type": "step_limit",
        },
    ]

    metrics = compute_agent_metrics("agent_a", trial_results, 3, compute_cis=False)

    # Only task_1 succeeded, average cost of successful trials = (0.001 + 0.0012 + 0.0011) / 3 =
    # 0.0011
    assert abs(metrics.cost_per_success - 0.0011) < 0.0001


def test_bootstrap_ci_deterministic():
    """Test that bootstrap CI is deterministic with same seed."""
    data = [1.0, 2.0, 3.0, 4.0, 5.0] * 10

    result1 = compute_bootstrap_ci(data, mean_statistic, n_resamples=1000, random_seed=42)
    result2 = compute_bootstrap_ci(data, mean_statistic, n_resamples=1000, random_seed=42)

    assert result1.ci_lower == result2.ci_lower
    assert result1.ci_upper == result2.ci_upper
    assert result1.point_estimate == result2.point_estimate


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
