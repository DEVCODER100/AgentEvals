"""HTTP API behind the local web page.

This server can start agent commands on the computer, so it is meant for one person
on 127.0.0.1. The request checks below stop other websites open in the same browser
from driving it.
"""

import os
import tempfile
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agenteval.metrics.compare import compare_runs, describe
from agenteval.report import generate_report, list_runs
from agenteval.report.insights import build_insights
from agenteval.report.web.server_paths import task_folders
from agenteval.runner import Runner, RunnerConfig
from agenteval.storage import get_db_connection
from agenteval.tasks import load_tasks

STATIC = Path(__file__).parent / "static"


class RunRequest(BaseModel):
    """What the Run page sends."""

    folder: str
    task_ids: list[str] = Field(min_length=1)
    agents: list[str] = Field(min_length=1)
    trials: int = Field(default=1, ge=1, le=50)
    sandbox: str = Field(default="local", pattern="^(local|docker)$")
    max_cost: float | None = Field(default=None, gt=0)


@dataclass
class Job:
    """The run currently (or last) started from the page. Only one at a time."""

    total: int
    runner: Runner | None = None
    state: str = "running"  # running | done | error
    error: str | None = None


def _start_job(job: Job, config: RunnerConfig) -> None:
    """Run the evaluation in the background, recording how it ended."""

    def work() -> None:
        try:
            # Created here because a SQLite connection belongs to the thread that made it.
            job.runner = Runner(config)
            job.runner.run()
            job.state = "done"
        except Exception as exc:  # noqa: BLE001 - shown to the user on the page
            job.error = f"{type(exc).__name__}: {exc}"
            job.state = "error"

    threading.Thread(target=work, daemon=True).start()


def _finished_trials(db_path: Path, run_id: int) -> int:
    conn = get_db_connection(db_path)
    try:
        row = conn.execute(
            "SELECT COUNT(*) FROM trials WHERE run_id = ? AND finished_at IS NOT NULL", (run_id,)
        ).fetchone()
        return int(row[0])
    finally:
        conn.close()


def create_app(db_path: Path, tasks_root: Path) -> FastAPI:
    """Build the app for one results file and one task folder, both fixed at launch."""
    app = FastAPI(title="AgentEval", docs_url=None, redoc_url=None, openapi_url=None)
    jobs: list[Job] = []
    lock = threading.Lock()

    @app.middleware("http")
    async def guard(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.method not in ("GET", "HEAD"):
            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "Cross-site request blocked"}, status_code=403)
            if not request.headers.get("content-type", "").startswith("application/json"):
                return JSONResponse({"detail": "JSON requests only"}, status_code=415)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"
        response.headers["Cache-Control"] = "no-store"
        return response

    # Rejects DNS-rebinding: a foreign domain pointed at 127.0.0.1 has the wrong Host.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    def require_run(run_id: int) -> dict[str, Any]:
        for run in list_runs(db_path) if db_path.exists() else []:
            if run["id"] == run_id:
                return dict(run)
        raise HTTPException(404, f"Run {run_id} was not found")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        return {
            "db": str(db_path),
            "has_anthropic_key": bool(os.environ.get("ANTHROPIC_API_KEY")),
        }

    @app.get("/api/tasks")
    def tasks() -> list[dict[str, Any]]:
        folders = []
        for name, path in task_folders(tasks_root).items():
            try:
                loaded = load_tasks(path)
                items = [
                    {
                        "id": t.id,
                        "category": t.category,
                        "difficulty": t.difficulty,
                        "description": t.description,
                        "prompt": t.prompt,
                    }
                    for t in loaded
                ]
                folders.append({"name": name, "tasks": items, "error": None})
            except Exception as exc:  # noqa: BLE001 - shown next to the folder
                folders.append({"name": name, "tasks": [], "error": str(exc)})
        return folders

    @app.get("/api/runs")
    def runs() -> list[dict[str, Any]]:
        if not db_path.exists():
            return []
        return [
            {"id": r["id"], "started_at": r["started_at"], "status": r["status"]}
            for r in list_runs(db_path)
        ]

    @app.get("/api/runs/{run_id}/insights")
    def insights(run_id: int) -> dict[str, Any]:
        run = require_run(run_id)
        conn = get_db_connection(db_path)
        try:
            task_dir = conn.execute("SELECT task_dir FROM runs WHERE id = ?", (run_id,)).fetchone()
        finally:
            conn.close()
        folders = [Path(task_dir[0]), *task_folders(tasks_root).values()]
        return build_insights(db_path, run["id"], folders)

    @app.get("/api/runs/{run_id}/report")
    def report(run_id: int) -> PlainTextResponse:
        require_run(run_id)
        with tempfile.TemporaryDirectory(prefix="agenteval_report_") as tmp:
            content = generate_report(
                str(db_path), run_id, Path(tmp) / "report.md", format="markdown"
            )
        name = f"run_{run_id}.md"
        return PlainTextResponse(
            content, headers={"Content-Disposition": f'attachment; filename="{name}"'}
        )

    @app.get("/api/compare")
    def compare(before: int, after: int, threshold: float = 0.05) -> dict[str, Any]:
        require_run(before)
        require_run(after)
        try:
            result = compare_runs(db_path, before, db_path, after, threshold)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {**result.to_dict(), "sentences": [describe(a) for a in result.agents]}

    @app.post("/api/runs", status_code=202)
    def start(body: RunRequest) -> dict[str, int]:
        folder = task_folders(tasks_root).get(body.folder)
        if folder is None:
            raise HTTPException(400, "Unknown task folder")
        known = {t.id for t in load_tasks(folder)}
        unknown = sorted(set(body.task_ids) - known)
        if unknown:
            raise HTTPException(400, f"Unknown tasks: {', '.join(unknown)}")
        config = RunnerConfig(
            agents=[a.strip() for a in body.agents],
            tasks_dir=folder,
            task_ids=body.task_ids,
            trials=body.trials,
            sandbox_type=body.sandbox,
            max_cost=body.max_cost,
            out_db=db_path,
        )
        with lock:
            if jobs and jobs[-1].state == "running":
                raise HTTPException(409, "A run is already in progress")
            job = Job(total=len(set(body.task_ids)) * len(body.agents) * body.trials)
            jobs[:] = [job]
            _start_job(job, config)
        return {"total": job.total}

    @app.get("/api/job")
    def job_status() -> dict[str, Any]:
        if not jobs:
            return {"state": "idle"}
        job = jobs[-1]
        state = job.state
        run_id = job.runner.run_id if job.runner else None
        return {
            "state": state,
            "error": job.error,
            "total": job.total,
            "run_id": run_id,
            "done": _finished_trials(db_path, run_id) if run_id else 0,
        }

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
