from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from agenteval.runner import Runner, RunnerConfig
from agenteval.tasks import load_tasks

app = typer.Typer(help="AgentEval - Evaluate AI agents on multi-step tasks")
console = Console()


@app.command()
def version() -> None:
    """Show version."""
    print("agenteval v0.1.0")


@app.command()
def run(
    agents: str = typer.Option(
        "mock",
        help="Comma-separated list of agents (e.g., mock,ollama:llama3,anthropic:claude-3-5-sonnet-20241022,cli:python my_agent.py,http:http://localhost:8080)",
    ),
    tasks: str = typer.Option("tasks/", help="Path to task directory"),
    trials: int = typer.Option(1, help="Number of trials per agent-task combo"),
    sandbox: str = typer.Option("local", help="Sandbox type (local|docker)"),
    out: str = typer.Option("results.db", help="Output SQLite database"),
    workers: int = typer.Option(1, help="Number of parallel workers"),
    max_cost: float = typer.Option(None, help="Maximum estimated cost in USD"),
    resume: bool = typer.Option(False, help="Resume from previous run"),
    seed: int = typer.Option(42, help="Base random seed"),
) -> None:
    """Run agents on tasks and record results."""
    agent_list = [a.strip() for a in agents.split(",")]

    config = RunnerConfig(
        agents=agent_list,
        tasks_dir=Path(tasks),
        trials=trials,
        sandbox_type=sandbox,
        out_db=Path(out),
        workers=workers,
        max_cost=max_cost,
        resume=resume,
        seed=seed,
    )

    runner = Runner(config)
    result = runner.run()

    print(f"\nRun {result.run_id} completed:")
    print(f"  Total trials: {result.total_trials}")
    print(f"  Completed: {result.completed}")
    print(f"  Failed: {result.failed}")
    print(f"  Timeout: {result.timeout}")
    print(f"  Error: {result.error}")
    print(f"  Total cost: ${result.total_cost:.6f}")
    print(f"  Total time: {result.total_time:.2f}s")


@app.command()
def report(
    db: str = typer.Option("results.db", help="SQLite database path"),
    run_id: int = typer.Option(None, help="Run ID to generate report for (default: latest)"),
    format: str = typer.Option("markdown", help="Output format (markdown|html)"),
    output: str = typer.Option("report.md", help="Output file path"),
    no_trajectories: bool = typer.Option(False, help="Exclude failed trajectories"),
) -> None:
    """Generate a report from results."""
    from agenteval.report import generate_report, list_runs

    runs = list_runs(db)
    if not runs:
        print("No runs found in database")
        raise typer.Exit(1)

    target_run_id = run_id
    if target_run_id is None:
        target_run_id = runs[0]["id"]
        print(f"Using latest run: {target_run_id}")

    print(f"Generating {format} report for run {target_run_id}...")
    generate_report(
        db_path=db,
        run_id=target_run_id,
        output_path=output,
        format=format,
        include_trajectories=not no_trajectories,
    )
    print(f"Report written to {output}")


@app.command()
def list_tasks(directory: str = typer.Option("tasks/", help="Path to task directory")) -> None:
    """List available tasks."""
    task_dir = Path(directory)
    try:
        tasks = load_tasks(task_dir)
    except Exception as e:
        print(f"Error loading tasks: {e}")
        raise typer.Exit(1) from e

    table = Table(title="Available Tasks")
    table.add_column("ID", style="cyan")
    table.add_column("Category", style="green")
    table.add_column("Difficulty", style="yellow")
    table.add_column("Description", style="white")

    for task in tasks:
        table.add_row(
            task.id,
            task.category,
            task.difficulty,
            task.description,
        )

    console.print(table)


def _require(*modules: str, extra: str) -> None:
    """Stop with the fix-it command when an optional extra is not installed."""
    import importlib.util

    if any(importlib.util.find_spec(m) is None for m in modules):
        print(f"This needs extra packages. Run: uv sync --extra {extra}")
        raise typer.Exit(1)


@app.command()
def ui(
    port: int = typer.Option(8000, help="Port on this computer"),
    db: str = typer.Option("results.db", help="SQLite results database"),
    tasks: str = typer.Option("tasks", help="Task folder"),
    browser: bool = typer.Option(True, help="Open the page in your web browser"),
) -> None:
    """Open the web app on this computer (needs: uv sync --extra web)."""
    _require("fastapi", "uvicorn", extra="web")
    import threading
    import webbrowser

    import uvicorn

    from agenteval.report.web.server import create_app

    url = f"http://127.0.0.1:{port}"
    print(f"AgentEval is at {url}  (press Ctrl+C to stop)")
    if browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    # Loopback only, on purpose: the page can start commands on this computer.
    uvicorn.run(create_app(Path(db), Path(tasks)), host="127.0.0.1", port=port)


if __name__ == "__main__":
    app()
