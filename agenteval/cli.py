from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from agenteval.tasks import load_tasks

app = typer.Typer(help="AgentEval - Evaluate AI agents on multi-step tasks")
console = Console()


@app.command()
def version() -> None:
    """Show version."""
    print("agenteval v0.1.0")


@app.command()
def run(
    agents: str = typer.Option("mock", help="Comma-separated list of agents"),
    tasks: str = typer.Option("tasks/", help="Path to task directory"),
    trials: int = typer.Option("1", help="Number of trials per agent-task combo"),
    sandbox: str = typer.Option("local", help="Sandbox type (local|docker)"),
    out: str = typer.Option("results.db", help="Output SQLite database"),
) -> None:
    """Run agents on tasks and record results."""
    print(f"Would run agents '{agents}' on tasks '{tasks}' with {trials} trials")


@app.command()
def report(db: str = typer.Option("results.db", help="SQLite database path")) -> None:
    """Generate a report from results."""
    print(f"Would generate report from {db}")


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


if __name__ == "__main__":
    app()