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
        help="Comma-separated list of agents (e.g., mock,ollama:llama3,"
            "anthropic:claude-3-5-sonnet-20241022,cli:python my_agent.py,http:http://localhost:8080)",
    ),
    tasks: str = typer.Option("tasks/", help="Path to task directory"),
    trials: int = typer.Option(1, help="Number of trials per agent-task combo"),
    sandbox: str = typer.Option("local", help="Sandbox type (local|docker)"),
    out: str = typer.Option("results.db", help="Output SQLite database"),
    workers: int = typer.Option(1, help="Number of parallel workers"),
    max_cost: float = typer.Option(None, help="Maximum estimated cost in USD"),
    resume: bool = typer.Option(False, help="Resume from previous run"),
    seed: int = typer.Option(42, help="Base random seed"),
    judge: str = typer.Option(
        None, help="Extra DeepEval score: ollama:<model> or anthropic:<model>"
    ),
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
        judge=judge,
    )

    try:
        runner = Runner(config)
    except ValueError as e:
        print(f"Cannot start: {e}")
        raise typer.Exit(1) from e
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


@app.command()
def export_promptfoo(
    tasks: str = typer.Option("tasks/practice", help="Path to task directory"),
    provider: str = typer.Option("ollama:chat:llama3", help="promptfoo provider id"),
    output: str = typer.Option("promptfooconfig.yaml", help="File to write"),
    force: bool = typer.Option(False, help="Replace the file if it exists"),
) -> None:
    """Write a promptfoo config from tasks (text replies only, see the file header)."""
    from agenteval.report.promptfoo import write_config

    try:
        count, skipped = write_config(load_tasks(Path(tasks)), provider, Path(output), force)
    except (ValueError, OSError) as e:
        print(f"Cannot export: {e}")
        raise typer.Exit(1) from e
    print(f"Wrote {count} tests to {output}")
    for task_id, reason in skipped.items():
        print(f"  Skipped {task_id}: {reason}")


def _run_ids(db: str) -> list[int]:
    """Run ids in a results file, newest first."""
    from agenteval.report import list_runs

    if not Path(db).exists():
        return []
    return sorted((r["id"] for r in list_runs(db)), reverse=True)


@app.command()
def insights(
    db: str = typer.Option("results.db", help="SQLite results database"),
    run_id: int = typer.Option(None, help="Run to explain (default: latest)"),
    tasks: str = typer.Option("tasks", help="Task folder, used to show expected output"),
) -> None:
    """Explain what failed in a run and why, from recorded results only."""
    from agenteval.report.insights import build_insights
    from agenteval.report.web.server_paths import task_folders

    ids = _run_ids(db)
    target = run_id if run_id is not None else (ids[0] if ids else None)
    if target not in ids:
        print(f"No such run in {db}")
        raise typer.Exit(1)
    data = build_insights(db, target, list(task_folders(Path(tasks)).values()))
    print(f"Run {target}")
    for line in data["headlines"]:
        print(f"  {line}")
    if data["problems"]:
        print("\nTop failure patterns")
    for number, p in enumerate(data["problems"][:3], 1):
        print(f"{number}. {p['title']}: {p['count']} trials")
        print(f"   Tasks: {', '.join(p['tasks'])}")
        if p["common_message"]:
            print(f"   Most common message: {p['common_message']}")
        print(f"   Examples: {'; '.join(p['examples'])}")
        print(f"   Suggestion: {p['advice']}")


@app.command()
def gate(
    db: str = typer.Option("results.db", help="Database with the new run"),
    baseline_db: str = typer.Option(None, help="Database with the old run (default: --db)"),
    before: int = typer.Option(None, help="Old run id (default: the one before --after)"),
    after: int = typer.Option(None, help="New run id (default: latest)"),
    threshold: float = typer.Option(0.05, help="Allowed drop, 0.05 means 5 points"),
) -> None:
    """Compare two runs. Exit 1 if the new one is worse, 2 if they cannot be compared."""
    from agenteval.metrics.compare import compare_runs, describe

    old_db = baseline_db or db
    new_ids = _run_ids(db)
    new_run = after if after is not None else (new_ids[0] if new_ids else None)
    old_ids = _run_ids(old_db)
    if before is None:
        # In one shared file "before" means the run preceding the new one.
        if Path(old_db).resolve() == Path(db).resolve() and new_run is not None:
            old_ids = [i for i in old_ids if i < new_run]
        before = old_ids[0] if old_ids else None
    if new_run is None or before is None:
        print("Cannot compare: two runs are needed")
        raise typer.Exit(2)
    try:
        result = compare_runs(old_db, before, db, new_run, threshold)
    except ValueError as e:
        print(f"Cannot compare: {e}")
        raise typer.Exit(2) from e
    print(f"Run {before} ({old_db}) -> run {new_run} ({db})")
    for agent in result.agents:
        print(describe(agent))
        if agent.better:
            print(f"  Better: {', '.join(agent.better)}")
        if agent.worse:
            print(f"  Worse: {', '.join(agent.worse)}")
    for failure in result.failures:
        print(f"FAIL {failure}")
    print("GATE PASSED" if result.passed else "GATE FAILED")
    raise typer.Exit(0 if result.passed else 1)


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
