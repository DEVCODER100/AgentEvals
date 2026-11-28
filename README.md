# AgentEval

Open-source framework to evaluate AI agents on multi-step tasks in sandboxed environments.

## Quick Start

```bash
uv venv && source .venv/bin/activate
uv pip install -e .
agenteval --help
```

## Architecture

- `agenteval/tasks/` - Task specs (YAML) + loader + validation
- `agenteval/agents/` - Agent interface + adapters
- `agenteval/sandbox/` - Isolated execution environments
- `agenteval/runner/` - Runs tasks x agents x trials
- `agenteval/graders/` - Deterministic and trajectory-based graders
- `agenteval/metrics/` - pass@1, consistency, steps, cost, latency
- `agenteval/storage/` - SQLite schema + queries
- `agenteval/report/` - Markdown/HTML + Streamlit dashboard

## License

MIT