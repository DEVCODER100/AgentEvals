"""Report templates for markdown and HTML output."""

from datetime import datetime
from typing import Any

from agenteval.metrics import RunMetrics


def format_datetime(dt_str: str | None) -> str:
    """Format ISO datetime string for display."""
    if not dt_str:
        return "N/A"
    try:
        dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    except Exception:
        return dt_str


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


def format_ci(ci_lower: float | None, ci_upper: float | None) -> str:
    """Format confidence interval."""
    if ci_lower is None or ci_upper is None:
        return "N/A"
    return f"[{ci_lower:.3f}, {ci_upper:.3f}]"


def render_leaderboard_table(metrics: RunMetrics) -> str:
    """Render the leaderboard markdown table."""
    lines = []
    lines.append(
        "| Agent | Tasks | Trials | Pass@1 | Pass^k | Cost/Success | Avg Time | Consistency |"
    )
    lines.append(
        "|-------|-------|--------|--------|--------|--------------|----------|-------------|"
    )

    # Sort agents by pass@k descending, then pass@1
    sorted_agents = sorted(
        metrics.agents.values(), key=lambda a: (-a.pass_at_k, -a.pass_at_1, a.agent_name)
    )

    for agent in sorted_agents:
        pass_at_1 = f"{agent.pass_at_1:.1%}"
        pass_at_k = f"{agent.pass_at_k:.1%}"
        cost_per_success = format_cost(agent.cost_per_success)
        avg_time = format_duration(agent.mean_latency)

        # Consistency: fraction of tasks where pass@k = 1.0 (all trials passed)
        n_tasks = agent.n_tasks
        if n_tasks > 0:
            n_consistent = sum(1 for tm in agent.task_metrics.values() if tm.pass_at_k == 1.0)
            consistency = f"{n_consistent}/{n_tasks}"
        else:
            consistency = "N/A"

        lines.append(
            f"| {agent.agent_name} | {agent.n_tasks} | {agent.n_trials_total} | {pass_at_1} | "
            f"{pass_at_k} | {cost_per_success} | {avg_time} | {consistency} |"
        )

    return "\n".join(lines)


def render_category_breakdown(metrics: RunMetrics) -> str:
    """Render category breakdown table."""
    if not metrics.category_breakdown:
        return "_No category data available_"

    lines = []
    lines.append("| Category | Pass@1 | Pass^k |")
    lines.append("|----------|--------|--------|")

    for category, stats in sorted(metrics.category_breakdown.items()):
        pass_at_1 = f"{stats['pass_at_1']:.1%}"
        pass_at_k = f"{stats['pass_at_k']:.1%}"
        lines.append(f"| {category} | {pass_at_1} | {pass_at_k} |")

    return "\n".join(lines)


def render_difficulty_breakdown(metrics: RunMetrics) -> str:
    """Render difficulty breakdown table."""
    if not metrics.difficulty_breakdown:
        return "_No difficulty data available_"

    lines = []
    lines.append("| Difficulty | Pass@1 | Pass^k |")
    lines.append("|------------|--------|--------|")

    for difficulty, stats in sorted(metrics.difficulty_breakdown.items()):
        pass_at_1 = f"{stats['pass_at_1']:.1%}"
        pass_at_k = f"{stats['pass_at_k']:.1%}"
        lines.append(f"| {difficulty} | {pass_at_1} | {pass_at_k} |")

    return "\n".join(lines)


def render_failure_breakdown(metrics: RunMetrics) -> str:
    """Render failure type breakdown."""
    # Aggregate all failure types across agents
    all_failures: dict[str, int] = {}
    for agent in metrics.agents.values():
        for ft, count in agent.failure_type_distribution.items():
            all_failures[ft] = all_failures.get(ft, 0) + count

    if not all_failures:
        return "_No failures recorded_"

    lines = []
    lines.append("| Failure Type | Count |")
    lines.append("|--------------|-------|")

    for ft, count in sorted(all_failures.items(), key=lambda x: -x[1]):
        lines.append(f"| {ft} | {count} |")

    return "\n".join(lines)


def render_paired_comparisons(metrics: RunMetrics) -> str:
    """Render paired bootstrap comparison table."""
    if not metrics.paired_comparisons:
        return "_No paired comparisons available (need 2+ agents)_"

    lines = []
    lines.append("| Comparison | Mean Diff | 95% CI | Significance |")
    lines.append("|------------|-----------|--------|--------------|")

    for (agent_a, agent_b), result in sorted(metrics.paired_comparisons.items()):
        mean_diff = f"{result.point_estimate:+.3f}"
        ci = format_ci(result.ci_lower, result.ci_upper)
        # Significance: CI doesn't include 0
        significant = "✓" if (result.ci_lower > 0 or result.ci_upper < 0) else "✗"
        lines.append(f"| {agent_a} vs {agent_b} | {mean_diff} | {ci} | {significant} |")

    return "\n".join(lines)


def render_failed_trajectories(failed_trajectories: dict[str, list[dict[str, Any]]]) -> str:
    """Render failed trajectories section."""
    if not failed_trajectories:
        return "_No failed trials to display_"

    lines = []
    lines.append("## Failed Trajectories")
    lines.append("")
    lines.append("*Limited to 5 failures per agent. Expand each to see step-by-step details.*")
    lines.append("")

    for agent_name, failures in sorted(failed_trajectories.items()):
        lines.append(f"### {agent_name} ({len(failures)} failures shown)")
        lines.append("")

        for i, failure in enumerate(failures):
            lines.append(
                f"#### Failure {i + 1}: Task `{failure['task_id']}`, "
                f"Trial {failure['trial_index']} (seed={failure['seed']})"
            )
            lines.append("")
            lines.append(f"- **Status**: {failure['status']}")
            if failure["error_type"]:
                lines.append(f"- **Error Type**: {failure['error_type']}")
            if failure["error_message"]:
                lines.append(f"- **Error**: {failure['error_message']}")
            lines.append(f"- **Duration**: {format_duration(failure['total_time'])}")
            lines.append(f"- **Tokens**: {failure['total_tokens'] or 'N/A'}")
            lines.append(f"- **Cost**: {format_cost(failure['cost_usd'])}")
            lines.append("")

            if failure["steps"]:
                lines.append("**Trajectory Steps:**")
                lines.append("")
                for step in failure["steps"]:
                    lines.append(f"**Step {step['step_number']}** - Tool: `{step['tool_name']}`")
                    lines.append("")
                    lines.append("```json")
                    lines.append(str(step["tool_input"]))
                    lines.append("```")
                    lines.append("")
                    if step["observation"]:
                        obs = step["observation"][:500] + (
                            "..." if len(step["observation"]) > 500 else ""
                        )
                        lines.append(f"> {obs}")
                        lines.append("")
                    if step["token_usage"]:
                        lines.append(f"*Tokens: {step['token_usage']}*")
                        lines.append("")
            else:
                lines.append("*No trajectory steps recorded*")
                lines.append("")

            lines.append("---")
            lines.append("")

    return "\n".join(lines)


def render_run_metadata(run_info: dict[str, Any], metrics: RunMetrics) -> str:
    """Render run metadata section."""
    lines = []
    lines.append("## Run Metadata")
    lines.append("")
    lines.append(f"- **Run ID**: {run_info.get('id', 'N/A')}")
    lines.append(f"- **Started**: {format_datetime(run_info.get('started_at'))}")
    lines.append(f"- **Finished**: {format_datetime(run_info.get('finished_at'))}")
    lines.append(f"- **Status**: {run_info.get('status', 'N/A')}")
    lines.append(f"- **Framework Version**: {run_info.get('framework_version', 'N/A')}")
    lines.append(f"- **Git Commit**: {run_info.get('git_commit', 'N/A')}")
    lines.append(f"- **Task Directory**: {run_info.get('task_dir', 'N/A')}")
    lines.append(f"- **Sandbox**: {run_info.get('sandbox_type', 'N/A')}")
    lines.append(f"- **Trials per Task**: {run_info.get('num_trials', 'N/A')}")
    lines.append(f"- **Max Cost**: {format_cost(run_info.get('max_cost'))}")
    lines.append("")
    lines.append("### Agent Configurations")
    lines.append("")
    agent_configs = run_info.get("agent_configs", [])
    if agent_configs:
        for ac in agent_configs:
            lines.append(f"- **{ac.get('name', 'Unknown')}** (`{ac.get('type', 'unknown')}`)")
            for k, v in ac.items():
                if k not in ("name", "type"):
                    lines.append(f"  - {k}: {v}")
    else:
        lines.append("_No agent configurations recorded_")
    lines.append("")

    return "\n".join(lines)


def render_ci_details(metrics: RunMetrics) -> str:
    """Render confidence interval details."""
    lines = []
    lines.append("## Confidence Intervals (95%, Bootstrap)")
    lines.append("")

    has_cis = any(a.pass_at_1_ci is not None for a in metrics.agents.values())
    if not has_cis:
        lines.append("_Confidence intervals not computed for this run_")
        return "\n".join(lines)

    lines.append("### Pass@1")
    lines.append("")
    lines.append("| Agent | Point Estimate | 95% CI |")
    lines.append("|-------|----------------|--------|")
    for agent in sorted(metrics.agents.values(), key=lambda a: a.agent_name):
        if agent.pass_at_1_ci:
            lines.append(
                f"| {agent.agent_name} | {agent.pass_at_1:.3f} | "
                f"{format_ci(agent.pass_at_1_ci.ci_lower, agent.pass_at_1_ci.ci_upper)} |"
            )
        else:
            lines.append(f"| {agent.agent_name} | {agent.pass_at_1:.3f} | N/A |")
    lines.append("")

    lines.append("### Pass^k")
    lines.append("")
    lines.append("| Agent | Point Estimate | 95% CI |")
    lines.append("|-------|----------------|--------|")
    for agent in sorted(metrics.agents.values(), key=lambda a: a.agent_name):
        if agent.pass_at_k_ci:
            lines.append(
                f"| {agent.agent_name} | {agent.pass_at_k:.3f} | "
                f"{format_ci(agent.pass_at_k_ci.ci_lower, agent.pass_at_k_ci.ci_upper)} |"
            )
        else:
            lines.append(f"| {agent.agent_name} | {agent.pass_at_k:.3f} | N/A |")
    lines.append("")

    return "\n".join(lines)


def render_markdown_report(
    run_info: dict[str, Any],
    metrics: RunMetrics,
    trial_results: list[dict[str, Any]],
    task_info: dict[str, dict[str, str]],
    failed_trajectories: dict[str, list[dict[str, Any]]],
) -> str:
    """Render a complete markdown evaluation report."""
    lines = []

    # Title
    lines.append(f"# Agent Evaluation Report: Run {run_info.get('id', 'Unknown')}")
    lines.append("")

    # Disclaimer
    lines.append("> **Note**: This report may contain synthetic demo data from MockAgent runs.")
    lines.append("> Results should not be interpreted as real agent performance benchmarks.")
    lines.append("")

    # Summary
    lines.append("## Summary")
    lines.append("")
    n_agents = metrics.n_agents
    n_tasks = metrics.n_tasks
    total_trials = sum(a.n_trials_total for a in metrics.agents.values())
    completed_trials = sum(a.n_success_total for a in metrics.agents.values())
    lines.append(f"- **Agents Evaluated**: {n_agents}")
    lines.append(f"- **Tasks**: {n_tasks}")
    lines.append(f"- **Trials per Task**: {metrics.n_trials_per_task}")
    lines.append(f"- **Total Trials**: {total_trials}")
    lines.append(
        f"- **Completed Trials**: {completed_trials} "
        f"({completed_trials / total_trials * 100:.1f}% overall)"
        if total_trials > 0
        else "- **Completed Trials**: 0"
    )
    lines.append("")

    # Leaderboard
    lines.append("## Leaderboard")
    lines.append("")
    lines.append(render_leaderboard_table(metrics))
    lines.append("")

    # Confidence Intervals
    lines.append(render_ci_details(metrics))

    # Category Breakdown
    lines.append("## Performance by Category")
    lines.append("")
    lines.append(render_category_breakdown(metrics))
    lines.append("")

    # Difficulty Breakdown
    lines.append("## Performance by Difficulty")
    lines.append("")
    lines.append(render_difficulty_breakdown(metrics))
    lines.append("")

    # Paired Comparisons
    lines.append("## Paired Comparisons (Bootstrap)")
    lines.append("")
    lines.append(render_paired_comparisons(metrics))
    lines.append("")

    # Failure Breakdown
    lines.append("## Failure Analysis")
    lines.append("")
    lines.append(render_failure_breakdown(metrics))
    lines.append("")

    # Failed Trajectories
    if failed_trajectories:
        lines.append(render_failed_trajectories(failed_trajectories))

    # Run Metadata
    lines.append(render_run_metadata(run_info, metrics))

    # Footer
    lines.append("---")
    lines.append("")
    lines.append(
        f"*Report generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} by AgentEval*"
    )

    return "\n".join(lines)


def render_html_report(
    run_info: dict[str, Any],
    metrics: RunMetrics,
    trial_results: list[dict[str, Any]],
    task_info: dict[str, dict[str, str]],
    failed_trajectories: dict[str, list[dict[str, Any]]],
) -> str:
    """Render a complete HTML evaluation report."""
    md_content = render_markdown_report(
        run_info, metrics, trial_results, task_info, failed_trajectories
    )

    # Convert markdown to basic HTML (simple conversion for now)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AgentEval Report - Run {run_info.get("id", "Unknown")}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; 
        line-height: 1.6; max-width: 1000px; margin: 0 auto; padding: 20px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 1em 0; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #f5f5f5; }}
        tr:nth-child(even) {{ background-color: #fafafa; }}
        code {{ background: #f4f4f4; padding: 2px 4px; border-radius: 3px; }}
        pre {{ background: #f4f4f4; padding: 1em; border-radius: 5px; overflow-x: auto; }}
        blockquote {{ border-left: 4px solid #ddd; padding-left: 1em; color: #666; }}
        .warning {{ background: #fff3cd; border: 1px solid #ffc107; padding: 1em; 
        border-radius: 5px; margin: 1em 0; }}
        h1, h2, h3, h4 {{ color: #333; }}
        .metadata {{ font-size: 0.9em; color: #666; }}
    </style>
</head>
<body>
    <div class="warning">
        <strong>Note:</strong> This report may contain synthetic demo data from MockAgent runs.
        Results should not be interpreted as real agent performance benchmarks.
    </div>
"""

    # Simple markdown to HTML conversion
    import re

    # Headers
    html_content = md_content
    html_content = re.sub(r"^### (.*$)", r"<h3>\1</h3>", html_content, flags=re.MULTILINE)
    html_content = re.sub(r"^## (.*$)", r"<h2>\1</h2>", html_content, flags=re.MULTILINE)
    html_content = re.sub(r"^# (.*$)", r"<h1>\1</h1>", html_content, flags=re.MULTILINE)

    # Bold
    html_content = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", html_content)

    # Italic
    html_content = re.sub(r"\*(.*?)\*", r"<em>\1</em>", html_content)

    # Code blocks
    html_content = re.sub(
        r"```json\n(.*?)\n```",
        r'<pre><code class="json">\1</code></pre>',
        html_content,
        flags=re.DOTALL,
    )
    html_content = re.sub(r"`(.*?)`", r"<code>\1</code>", html_content)

    # Blockquotes
    html_content = re.sub(
        r"^> (.*$)", r"<blockquote>\1</blockquote>", html_content, flags=re.MULTILINE
    )

    # Tables (simple conversion)
    def convert_table(match: re.Match[str]) -> str:
        lines = match.group(0).strip().split("\n")
        if len(lines) < 2:
            return match.group(0)

        header = lines[0]
        lines[1]
        rows = lines[2:] if len(lines) > 2 else []

        # Parse header
        headers = [h.strip() for h in header.split("|")[1:-1]]
        html_table = (
            "<table><thead><tr>"
            + "".join(f"<th>{h}</th>" for h in headers)
            + "</tr></thead><tbody>"
        )

        for row in rows:
            cells = [c.strip() for c in row.split("|")[1:-1]]
            if cells:
                html_table += "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"

        html_table += "</tbody></table>"
        return html_table

    html_content = re.sub(r"^\|.*\|(?:\n\|.*\|)+", convert_table, html_content, flags=re.MULTILINE)

    # Horizontal rules
    html_content = re.sub(r"^---$", "<hr>", html_content, flags=re.MULTILINE)

    # Line breaks
    html_content = html_content.replace("\n\n", "</p><p>")
    html_content = "<p>" + html_content + "</p>"

    # Fix empty paragraphs and nested tags
    html_content = re.sub(r"<p>\s*</p>", "", html_content)
    html_content = re.sub(r"<p>(<h[1-6]>)", r"\1", html_content)
    html_content = re.sub(r"(</h[1-6]>)<p>", r"\1", html_content)
    html_content = re.sub(r"<p>(<table>)", r"\1", html_content)
    html_content = re.sub(r"(</table>)<p>", r"\1", html_content)
    html_content = re.sub(r"<p>(<blockquote>)", r"\1", html_content)
    html_content = re.sub(r"(</blockquote>)<p>", r"\1", html_content)
    html_content = re.sub(r"<p>(<hr>)", r"\1", html_content)
    html_content = re.sub(r"(<hr>)<p>", r"\1", html_content)
    html_content = re.sub(r"<p>(<pre>)", r"\1", html_content)
    html_content = re.sub(r"(</pre>)<p>", r"\1", html_content)
    html_content = re.sub(r'<p>(<div class="warning">)', r"\1", html_content)
    html_content = re.sub(r"(</div>)<p>", r"\1", html_content)

    html += html_content
    html += f"""
    <hr>
    <p class="metadata">Report generated at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    by AgentEval</p>
</body>
</html>"""

    return html
