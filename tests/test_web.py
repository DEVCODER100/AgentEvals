"""Web interface tests: no network and no browser (skipped without the web extra)."""

import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

from agenteval.cli import app as cli_app  # noqa: E402
from agenteval.report.web.server import create_app  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(tmp_path / "web.db", ROOT / "tasks"), base_url="http://127.0.0.1")


def _run(client: TestClient, **changes: Any) -> dict[str, Any]:
    """Start a run and wait for it to finish."""
    body = {"folder": "practice", "task_ids": ["sum_numbers"], "agents": ["mock:fail"], **changes}
    response = client.post("/api/runs", json=body)
    assert response.status_code == 202, response.text
    for _ in range(600):
        job: dict[str, Any] = client.get("/api/job").json()
        if job["state"] != "running":
            return job
        time.sleep(0.05)
    raise AssertionError("run did not finish")


def test_page_and_static_files_are_served(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "AgentEval" in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_empty_state_has_no_runs_and_creates_no_database(
    client: TestClient, tmp_path: Path
) -> None:
    assert client.get("/api/runs").json() == []
    assert client.get("/api/job").json() == {"state": "idle"}
    assert client.get("/api/runs/1/insights").status_code == 404
    assert not (tmp_path / "web.db").exists()


def test_tasks_are_listed_without_answers(client: TestClient) -> None:
    folders = {f["name"]: f["tasks"] for f in client.get("/api/tasks").json()}
    assert {"main", "practice"} <= set(folders)
    assert all("checker" not in task for tasks in folders.values() for task in tasks)


def test_run_then_insights_explain_the_failure(client: TestClient) -> None:
    job = _run(client)
    assert (job["state"], job["done"], job["total"]) == ("done", 1, 1)

    data = client.get(f"/api/runs/{job['run_id']}/insights").json()
    assert data["agents"][0]["passed"] == 0
    failure = data["failures"][0]
    assert failure["task"] == "sum_numbers"
    assert failure["kind"] == "crashed"  # the demo "fail" agent raises on purpose
    assert "sum.txt" in failure["expected"]
    assert "Most common problem" in " ".join(data["headlines"])
    assert "sum_numbers" in client.get(f"/api/runs/{job['run_id']}/report").text


def test_only_the_chosen_tasks_are_run(client: TestClient) -> None:
    job = _run(client, task_ids=["sum_numbers", "reverse_lines"])
    data = client.get(f"/api/runs/{job['run_id']}/insights").json()
    assert {f["task"] for f in data["failures"]} == {"sum_numbers", "reverse_lines"}
    assert data["agents"][0]["trials"] == 2


@pytest.mark.parametrize(
    "changes",
    [{"folder": "..\\.."}, {"task_ids": ["nope"]}, {"agents": []}, {"trials": 0}],
)
def test_bad_requests_are_rejected(client: TestClient, changes: dict[str, Any]) -> None:
    body = {"folder": "practice", "task_ids": ["sum_numbers"], "agents": ["mock:fail"], **changes}
    assert client.post("/api/runs", json=body).status_code in (400, 422)


def test_unknown_agent_is_reported(client: TestClient) -> None:
    job = _run(client, agents=["nonsense"])
    assert job["state"] == "error"
    assert "Unknown agent type" in job["error"]


def test_other_websites_cannot_start_runs(client: TestClient) -> None:
    body = {"folder": "practice", "task_ids": ["sum_numbers"], "agents": ["mock:fail"]}
    foreign = client.post("/api/runs", json=body, headers={"Origin": "http://evil.example"})
    assert foreign.status_code == 403
    assert client.post("/api/runs", content=b"{}").status_code == 415
    assert client.get("/api/runs", headers={"Host": "evil.example"}).status_code == 400


def test_ui_command_serves_loopback_only(monkeypatch: pytest.MonkeyPatch) -> None:
    uvicorn = pytest.importorskip("uvicorn")
    seen: dict[str, Any] = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: seen.update(kwargs))
    result = CliRunner().invoke(cli_app, ["ui", "--no-browser", "--port", "8123"])
    assert result.exit_code == 0, result.output
    assert seen == {"host": "127.0.0.1", "port": 8123}
