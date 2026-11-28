# AgentEval

Open-source framework to evaluate AI agents on multi-step tasks in sandboxed environments.

## Stack
- Python 3.11+, managed with `uv`
- pydantic v2 (schemas), typer (CLI), pytest, ruff, mypy
- Docker (sandbox, via docker SDK) with a local-subprocess fallback for CI
- SQLite (results), Streamlit (dashboard)
- GitHub Actions (CI)

## Architecture (keep these boundaries clean)
- `agenteval/tasks/`     task specs (YAML) + loader + validation
- `agenteval/agents/`    Agent interface + adapters (mock, ReAct baseline, Ollama, API model, external CLI/HTTP agent)
- `agenteval/sandbox/`   isolated execution environment for each trial
- `agenteval/runner/`    runs tasks x agents x trials, records trajectories
- `agenteval/graders/`   deterministic, trajectory-based, LLM-judge graders
- `agenteval/metrics/`   pass@1, consistency (pass^k), steps, cost, latency, bootstrap CIs
- `agenteval/storage/`   SQLite schema + queries
- `agenteval/report/`    markdown/HTML report + Streamlit dashboard
- `tasks/`               the benchmark task library (YAML + fixture files)
- `tests/`, `docs/`, `examples/`

## Conventions
- Type hints everywhere; `ruff` + `mypy` must pass.
- Every module has tests. Run `pytest -q` before saying a task is done.
- Small functions, docstrings explaining WHY, not just what.
- Never hardcode API keys; read from environment variables. Provide `.env.example`.
- The mock agent must allow the entire pipeline to run with zero cost and no network.
- Do not invent benchmark results anywhere (README, docs, tests). Results come only from real runs.

## Workflow rules
- Work in small steps. Before big changes, state a short plan.
- After each task: run tests, summarize what changed, list anything unfinished.
- Ask me before adding new dependencies.
