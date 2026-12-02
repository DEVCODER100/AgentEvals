"""Streamlit dashboard for interactive evaluation results exploration."""

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agenteval.metrics import compute_run_metrics
from agenteval.storage.queries import get_run_info, get_trial_results, get_trial_trajectory


def get_db_connection(db_path: str) -> sqlite3.Connection:
    """Get a database connection."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


@st.cache_data
def load_runs(db_path: str) -> list[dict[str, Any]]:
    """Load all runs from database."""
    conn = get_db_connection(db_path)
    cursor = conn.execute("SELECT * FROM runs ORDER BY id DESC")
    runs = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return runs


@st.cache_data
def load_run_data(db_path: str, run_id: int) -> tuple[dict, list, dict]:
    """Load run info, trial results, and task info for a run."""
    conn = get_db_connection(db_path)

    # Get run info
    run_record = get_run_info(conn, run_id)
    if not run_record:
        conn.close()
        return {}, [], {}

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

    # Get trial results
    trial_records = get_trial_results(conn, run_id)
    trial_results = []
    for t in trial_records:
        steps_taken = len(get_trial_trajectory(conn, t.id))
        trial_results.append(
            {
                "steps_taken": steps_taken,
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
    import sys

    sys.path.insert(0, str(Path(db_path).parent))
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
    return run_info, trial_results, task_info


def format_duration(seconds: float | None) -> str:
    """Format duration in human-readable form."""
    if seconds is None:
        return "N/A"
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.1f}m"
    else:
        return f"{seconds / 3600:.1f}h"


def format_cost(cost: float | None) -> str:
    """Format cost in dollars."""
    if cost is None:
        return "N/A"
    if cost < 0.01:
        return f"${cost:.6f}"
    return f"${cost:.4f}"


def render_overview(metrics, run_info):
    """Render overview metrics."""
    col1, col2, col3, col4 = st.columns(4)

    total_trials = sum(a.n_trials_total for a in metrics.agents.values())
    completed_trials = sum(a.n_success_total for a in metrics.agents.values())

    with col1:
        st.metric("Agents", metrics.n_agents)
    with col2:
        st.metric("Tasks", metrics.n_tasks)
    with col3:
        st.metric("Trials per Task", metrics.n_trials_per_task)
    with col4:
        st.metric(
            "Overall Success Rate",
            f"{completed_trials / total_trials * 100:.1f}%" if total_trials > 0 else "0%",
        )


def render_leaderboard(metrics):
    """Render agent leaderboard table."""
    data = []
    for agent in sorted(
        metrics.agents.values(), key=lambda a: (-a.pass_at_k, -a.pass_at_1, a.agent_name)
    ):
        n_tasks = agent.n_tasks
        if n_tasks > 0:
            n_consistent = sum(1 for tm in agent.task_metrics.values() if tm.pass_at_k == 1.0)
            consistency = f"{n_consistent}/{n_tasks}"
        else:
            consistency = "N/A"

        data.append(
            {
                "Agent": agent.agent_name,
                "Tasks": agent.n_tasks,
                "Total Trials": agent.n_trials_total,
                "Pass@1": f"{agent.pass_at_1:.1%}",
                "Pass^k": f"{agent.pass_at_k:.1%}",
                "Cost/Success": format_cost(agent.cost_per_success),
                "Avg Time": format_duration(agent.mean_latency),
                "Consistency": consistency,
            }
        )

    if data:
        df = pd.DataFrame(data)
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No agent data available")


def render_category_breakdown(metrics):
    """Render category breakdown chart."""
    if not metrics.category_breakdown:
        st.info("No category data available")
        return

    data = []
    for category, agents in metrics.category_breakdown.items():
        for agent_name, stats in agents.items():
            data.append(
                {
                    "Category": category,
                    "Agent": agent_name,
                    "Pass@1": stats["pass_at_1"],
                    "Pass^k": stats["pass_at_k"],
                    "Tasks": stats["n_tasks"],
                }
            )

    df = pd.DataFrame(data)

    # Bar chart
    fig = px.bar(
        df,
        x="Category",
        y="Pass@1",
        color="Agent",
        barmode="group",
        title="Pass@1 by Category",
        text_auto=".1%",
    )
    fig.update_layout(yaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)


def render_difficulty_breakdown(metrics):
    """Render difficulty breakdown chart."""
    if not metrics.difficulty_breakdown:
        st.info("No difficulty data available")
        return

    data = []
    for difficulty, agents in metrics.difficulty_breakdown.items():
        for agent_name, stats in agents.items():
            data.append(
                {
                    "Difficulty": difficulty,
                    "Agent": agent_name,
                    "Pass@1": stats["pass_at_1"],
                    "Pass^k": stats["pass_at_k"],
                    "Tasks": stats["n_tasks"],
                }
            )

    df = pd.DataFrame(data)

    # Bar chart
    fig = px.bar(
        df,
        x="Difficulty",
        y="Pass@1",
        color="Agent",
        barmode="group",
        title="Pass@1 by Difficulty",
        text_auto=".1%",
    )
    fig.update_layout(yaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)


def render_cost_latency(metrics):
    """Render cost vs latency scatter plot."""
    data = []
    for agent in metrics.agents.values():
        if agent.mean_latency is not None and agent.cost_per_success is not None:
            data.append(
                {
                    "Agent": agent.agent_name,
                    "Avg Time (s)": agent.mean_latency,
                    "Cost per Success": agent.cost_per_success,
                    "Pass@1": agent.pass_at_1,
                    "Trials": agent.n_trials_total,
                }
            )

    if not data:
        st.info("No cost/latency data available")
        return

    df = pd.DataFrame(data)

    fig = px.scatter(
        df,
        x="Avg Time (s)",
        y="Cost per Success",
        color="Agent",
        size="Trials",
        hover_data=["Pass@1"],
        title="Cost vs Latency Trade-off",
        log_y=True,
    )
    fig.update_yaxes(tickformat="$,.6f")
    st.plotly_chart(fig, use_container_width=True)


def render_failure_analysis(metrics):
    """Render failure type breakdown."""
    all_failures: dict[str, int] = {}
    for agent in metrics.agents.values():
        for ft, count in agent.failure_type_distribution.items():
            all_failures[ft] = all_failures.get(ft, 0) + count

    if not all_failures:
        st.info("No failures recorded")
        return

    df = pd.DataFrame(
        [
            {"Failure Type": k, "Count": v}
            for k, v in sorted(all_failures.items(), key=lambda x: -x[1])
        ]
    )

    fig = px.pie(df, values="Count", names="Failure Type", title="Failure Type Distribution")
    st.plotly_chart(fig, use_container_width=True)

    # Also show table
    st.dataframe(df, use_container_width=True, hide_index=True)


def render_paired_comparisons(metrics):
    """Render paired bootstrap comparisons."""
    if not metrics.paired_comparisons:
        st.info("No paired comparisons available (need 2+ agents)")
        return

    data = []
    for (agent_a, agent_b), result in sorted(metrics.paired_comparisons.items()):
        significant = (result.ci_lower > 0) or (result.ci_upper < 0)
        data.append(
            {
                "Comparison": f"{agent_a} vs {agent_b}",
                "Mean Difference": result.point_estimate,
                "CI Lower": result.ci_lower,
                "CI Upper": result.ci_upper,
                "Significant": "✓" if significant else "✗",
            }
        )

    df = pd.DataFrame(data)

    # Forest plot
    fig = go.Figure()
    for _i, row in df.iterrows():
        color = "green" if row["Significant"] == "✓" else "red"
        fig.add_trace(
            go.Scatter(
                x=[row["CI Lower"], row["CI Upper"]],
                y=[row["Comparison"], row["Comparison"]],
                mode="lines",
                line={"color": color, "width": 3},
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[row["Mean Difference"]],
                y=[row["Comparison"]],
                mode="markers",
                marker={"color": color, "size": 10, "symbol": "diamond"},
                showlegend=False,
            )
        )

    fig.add_vline(x=0, line_dash="dash", line_color="gray")
    fig.update_layout(
        title="Paired Bootstrap Comparisons (95% CI)",
        xaxis_title="Mean Difference (Pass@1)",
        height=300,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        df[["Comparison", "Mean Difference", "CI Lower", "CI Upper", "Significant"]],
        use_container_width=True,
        hide_index=True,
    )


def render_ci_details(metrics):
    """Render confidence interval details."""
    has_cis = any(a.pass_at_1_ci is not None for a in metrics.agents.values())
    if not has_cis:
        st.info("Confidence intervals not computed for this run")
        return

    data = []
    for agent in sorted(metrics.agents.values(), key=lambda a: a.agent_name):
        if agent.pass_at_1_ci:
            data.append(
                {
                    "Agent": agent.agent_name,
                    "Pass@1": agent.pass_at_1,
                    "Pass@1 CI": f"[{agent.pass_at_1_ci.ci_lower:.3f}, "
                    f"{agent.pass_at_1_ci.ci_upper:.3f}]",
                    "Pass^k": agent.pass_at_k,
                    "Pass^k CI": f"[{agent.pass_at_k_ci.ci_lower:.3f}, "
                    f"{agent.pass_at_k_ci.ci_upper:.3f}]"
                    if agent.pass_at_k_ci
                    else "N/A",
                }
            )

    if data:
        df = pd.DataFrame(data)
        st.dataframe(df, use_container_width=True, hide_index=True)


def render_failed_trajectories(db_path: str, run_id: int) -> None:
    """Render failed trajectories viewer."""
    conn = get_db_connection(db_path)
    trial_records = get_trial_results(conn, run_id)

    failed_trials = [t for t in trial_records if t.status != "completed"]
    if not failed_trials:
        st.info("No failed trials in this run")
        conn.close()
        return

    st.subheader("Failed Trajectories")

    # Group by agent
    agents = list({t.agent_name for t in failed_trials})
    selected_agent = st.selectbox("Select Agent", agents, key="failed_agent_select")

    agent_failures = [t for t in failed_trials if t.agent_name == selected_agent]
    if not agent_failures:
        st.info(f"No failures for {selected_agent}")
        conn.close()
        return

    selected_failure = st.selectbox(
        "Select Failure",
        range(len(agent_failures)),
        format_func=lambda i: (
            f"Task: {agent_failures[i].task_id}, Trial: {agent_failures[i].trial_index}, "
            f"Seed: {agent_failures[i].seed}"
        ),
        key="failed_trial_select",
    )

    failure = agent_failures[selected_failure]

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Status", failure.status)
    with col2:
        st.metric("Duration", format_duration(failure.total_time))
    with col3:
        st.metric("Cost", format_cost(failure.cost_usd))

    if failure.error_type:
        st.error(f"**Error Type**: {failure.error_type}")
    if failure.error_message:
        st.error(f"**Error Message**: {failure.error_message}")

    # Steps are keyed by trial id (trajectory_id is not populated).
    steps = get_trial_trajectory(conn, failure.id)
    if steps:
        st.subheader("Trajectory Steps")
        for step in steps:
            with st.expander(f"Step {step.step_number}: {step.tool_name}"):
                st.json(step.tool_input)
                if step.observation:
                    st.text_area("Observation", step.observation, height=100, disabled=True)
                if step.token_usage:
                    st.caption(f"Tokens: {step.token_usage}")

    conn.close()


def render_results(default_db: str = "results.db") -> None:
    """Render the full results explorer (reused by the all-in-one app).

    Kept separate from ``main`` so the app can embed it without re-calling
    ``st.set_page_config`` (Streamlit allows that only once per script run).
    """
    # Sidebar: Database selection
    st.sidebar.header("Database")
    db_path = st.sidebar.text_input("Database Path", value=default_db)

    if not Path(db_path).exists():
        st.error(f"Database not found: {db_path}")
        st.info("Run an evaluation first with `agenteval run` to generate results.")
        return

    # Load runs
    runs = load_runs(db_path)
    if not runs:
        st.warning("No runs found in database")
        return

    # Run selection
    run_options = {f"Run {r['id']} ({r['started_at'][:19]}) - {r['status']}": r["id"] for r in runs}
    selected_run_label = st.sidebar.selectbox("Select Run", list(run_options.keys()))
    run_id = run_options[selected_run_label]

    # Load run data
    with st.spinner("Loading run data..."):
        run_info, trial_results, task_info = load_run_data(db_path, run_id)

    if not run_info:
        st.error("Failed to load run data")
        return

    # Compute metrics
    with st.spinner("Computing metrics..."):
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
            ci_resamples=500,  # Fewer resamples for faster UI
            random_seed=42,
        )

    # Run metadata
    with st.sidebar.expander("Run Info"):
        st.write(f"**Run ID**: {run_info['id']}")
        st.write(f"**Started**: {run_info['started_at']}")
        st.write(f"**Finished**: {run_info['finished_at'] or 'N/A'}")
        st.write(f"**Status**: {run_info['status']}")
        st.write(f"**Sandbox**: {run_info['sandbox_type']}")
        st.write(f"**Trials/Task**: {run_info['num_trials']}")
        st.write(f"**Max Cost**: {format_cost(run_info['max_cost'])}")
        st.write(f"**Framework**: {run_info['framework_version']}")
        if run_info["git_commit"]:
            st.write(f"**Git Commit**: {run_info['git_commit'][:8]}")

        st.write("**Agents**:")
        for ac in run_info["agent_configs"]:
            st.write(f"  - {ac.get('name', 'Unknown')} (`{ac.get('type', 'unknown')}`)")

    # Tabs for different views
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "📈 Overview",
            "🏆 Leaderboard",
            "📊 Breakdowns",
            "💰 Cost/Latency",
            "🔍 Failures",
            "📋 Trajectories",
        ]
    )

    with tab1:
        st.subheader("Run Overview")
        render_overview(metrics, run_info)
        st.divider()
        render_ci_details(metrics)

    with tab2:
        st.subheader("Agent Leaderboard")
        render_leaderboard(metrics)

    with tab3:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("By Category")
            render_category_breakdown(metrics)
        with col2:
            st.subheader("By Difficulty")
            render_difficulty_breakdown(metrics)

    with tab4:
        st.subheader("Cost vs Latency Trade-off")
        render_cost_latency(metrics)
        st.divider()
        st.subheader("Paired Comparisons (Bootstrap)")
        render_paired_comparisons(metrics)

    with tab5:
        st.subheader("Failure Analysis")
        render_failure_analysis(metrics)

    with tab6:
        render_failed_trajectories(db_path, run_id)


def main() -> None:
    """Standalone dashboard entry point."""
    st.set_page_config(
        page_title="AgentEval Dashboard",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("📊 AgentEval Dashboard")
    render_results()


if __name__ == "__main__":
    main()
