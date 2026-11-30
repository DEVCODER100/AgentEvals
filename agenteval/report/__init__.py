"""Report generation module for AgentEval."""

from agenteval.report.generator import (
    ReportGenerator,
    generate_report,
    list_runs,
)
from agenteval.report.templates import (
    render_html_report,
    render_markdown_report,
)

__all__ = [
    "ReportGenerator",
    "generate_report",
    "list_runs",
    "render_markdown_report",
    "render_html_report",
]
