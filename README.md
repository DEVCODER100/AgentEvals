# AgentEval

[![CI](https://github.com/USER/REPO/workflows/CI/badge.svg)](https://github.com/USER/REPO/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Open-source framework to evaluate AI agents on multi-step tasks in sandboxed environments.

## Overview

AgentEval evaluates AI agents (systems that use tools over multiple steps) on multi-step tasks. It provides:

- **Task specifications** in YAML with objective checkers
- **Multiple agent adapters**: Mock, ReAct baseline, Ollama, Anthropic, external CLI/HTTP
- **Sandboxed execution** (Docker or local subprocess fallback)
- **Multiple trial runs** for statistical significance
- **Graders**: Deterministic, trajectory-based, and LLM-as-judge
- **Metrics**: pass@1, pass^k consistency, cost, latency, bootstrap confidence intervals
- **Reports**: Markdown/HTML + interactive Streamlit dashboard
- **CI integration** with regression gate

## Quickstart

### Installation

```bash
# Using uv (recommended)
uv venv && source .venv/bin/activate
uv pip install -e ".[dashboard]"

# Or using pip
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dashboard]"
```

### Run a smoke evaluation

```powershell
uv sync --extra dev --extra dashboard --extra web
uv run --no-sync python -m agenteval.cli ui
```

This opens a page on `http://127.0.0.1:8000` (your computer only).

### Using Docker

```bash
# Build and run dashboard
docker compose up dashboard

# Run evaluation
docker compose --profile eval run --rm runner run --agents mock --tasks /app/tasks --trials 5 --out /app/data/results.db --sandbox local
```

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         CLI (typer)                             │
└─────────────────────────┬───────────────────────────────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        ▼                 ▼                 ▼
┌───────────────┐ ┌───────────────┐ ┌───────────────┐
│   Runner      │ │  Report Gen   │ │  Dashboard    │
│  (orchestrator)│ │  (markdown/   │ │  (Streamlit)  │
└───────┬───────┘ │   HTML)       │ └───────┬───────┘
        │         └───────┬───────┘         │
        ▼                 ▼                 ▼
┌─────────────────────────────────────────────────────────────────┐
│                      SQLite Storage                             │
│  runs, trials, trajectories, gradings, metrics (computed)      │
└─────────────────────────┬───────────────────────────────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        ▼                 ▼                 ▼
┌───────────────┐ ┌───────────────┐ ┌───────────────┐
│    Tasks      │ │    Agents     │ │   Sandboxes   │
│  (YAML specs) │ │  (interfaces) │ │  (isolated)   │
└───────────────┘ └───────┬───────┘ └───────────────┘
                          │
                 ┌────────┴────────┐
                 ▼                 ▼
         ┌─────────────┐   ┌──────────────┐
         │ Internal    │   │ External     │
         │ Agent       │   │ Agent (CLI)  │
         │ Adapters    │   │ /HTTP        │
         └─────────────┘   └──────┬───────┘
                 ▼                 ▼
         ┌─────────────┐   ┌──────────────┐
         │ MockAgent   │   │ Ollama/Anth│
         │ ReActAgent  │   │ rphicClient│
         └─────────────┘   └──────────────┘
```

### Data Flow

1. **Task Loading**: YAML files in `tasks/` are parsed into Task objects with checkers
2. **Agent Execution**: Agents receive tasks and interact via Tool calls within Sandbox boundaries
3. **Grading Pipeline**: Determined → Trajectory → LLM Judge graders produce structured feedback
4. **Metrics Computation**: pass@k, bootstrap CIs, cost/latency stats calculated from trial results
5. **Storage**: All raw data and computed metrics stored in SQLite for reproducibility

### Windows Compatibility

When running on Windows, the framework automatically:
- Forces UTF-8 encoding for stdout/stderr to handle Unicode characters
- Uses ASCII-safe output (no emoji) for regression gate scripts
- Supports both LocalSandbox (subprocess) and DockerSandbox

See `.github/workflows/ci.yml` for the Windows-specific test configuration.
```

## Project Structure

```
agenteval/
├── agenteval/
│   ├── agents/         # Agent interface + adapters
│   ├── graders/        # Deterministic, trajectory, LLM judge
│   ├── metrics/        # pass@1, pass^k, bootstrap CIs
│   ├── report/         # Report generator + Streamlit dashboard
│   ├── runner/         # Evaluation orchestration
│   ├── sandbox/        # Docker + Local sandboxes
│   ├── storage/        # SQLite schema + queries
│   └── tasks/          # Task loader + models
├── tasks/              # Benchmark task library (YAML)
├── tests/              # Test suite
├── docs/               # Documentation
├── scripts/            # Regression gate, utilities
└── examples/           # Example outputs
```

## Writing Tasks

Tasks are YAML files in the `tasks/` directory:

```yaml
id: "my_task"
category: "file_ops"
difficulty: "easy"
description: "Create a file with specific content"
prompt: |
  Create a file named output.txt with the content "Hello, AgentEval!"
setup:
  files: {}
checker:
  type: "file_exists"
  params:
    path: "output.txt"
max_steps: 5
timeout_seconds: 30
allowed_tools:
  - read_file
  - write_file
  - list_dir
  - run_shell
  - finish
```

### Checker Types

- `file_exists` - Check if file exists
- `file_contains` - Check if file contains text
- `file_equals` - Exact file content match
- `regex_match` - Regex pattern match
- `command_exit_code` - Check command exit code
- `json_schema` - Validate JSON against schema
- `csv_equals` - Compare CSV files (with tolerance)

## Adding Agents

### Built-in Agents

```bash
# Mock agent (deterministic, for testing)
agenteval run --agents mock --tasks tasks/

# ReAct with Ollama (local models)
agenteval run --agents ollama:llama3 --tasks tasks/

# ReAct with Anthropic
ANTHROPIC_API_KEY=sk-... agenteval run --agents anthropic:claude-3-5-sonnet-20241022 --tasks tasks/
```

### External Agents

Any agent that implements the JSON contract can be evaluated:

**CLI Agent:**
```bash
agenteval run --agents "cli:python my_agent.py" --tasks tasks/
```

**HTTP Agent:**
```bash
agenteval run --agents "http:http://localhost:8080" --tasks tasks/
```

The external agent must accept JSON requests and return JSON responses per the [contract](docs/external_agent_contract.md).

## Reports

### Markdown Report
```bash
agenteval report --db results.db --format markdown --output report.md
```

### HTML Report
```bash
agenteval report --db results.db --format html --output report.html
```

### Streamlit Dashboard
```bash
streamlit run agenteval/report/dashboard.py
```

Dashboard features:
- Run comparison and selection
- Agent leaderboard with confidence intervals
- Category/difficulty breakdowns
- Cost vs latency trade-off visualization
- Failure analysis with trajectory viewer
- Paired bootstrap comparisons

## Metrics

| Metric | Description |
|--------|-------------|
| **pass@1** | Mean success rate across trials |
| **pass^k** | Fraction of tasks solved in ALL k trials (consistency) |
| **Steps** | Mean/median steps to completion |
| **Latency** | Mean/median time per trial |
| **Cost** | Token cost per successful task |
| **CI** | 95% bootstrap confidence intervals |
| **Paired CI** | Bootstrap CI for agent A vs B difference |

See [docs/metrics.md](docs/metrics.md) for formulas and methodology.

## Configuration

### Environment Variables

```bash
# Anthropic API (for AnthropicClient)
ANTHROPIC_API_KEY=sk-...

# Ollama (default: http://localhost:11434)
OLLAMA_BASE_URL=http://localhost:11434

# Cost estimation prices (JSON)
AGENTEVAL_PRICES='{"gpt-4o": {"input": 5.0, "output": 15.0}, ...}'
```

### CLI Options

```bash
agenteval run --help
# Options:
#   --agents        Comma-separated agents
#   --tasks         Task directory
#   --trials        Trials per agent-task
#   --sandbox       local | docker
#   --out           Output database
#   --workers       Parallel workers
#   --max-cost      Cost guard (USD)
#   --resume        Resume interrupted run
#   --seed          Base random seed
```

## CI/CD

GitHub Actions workflow (`.github/workflows/ci.yml`):
- Lint (ruff)
- Type check (mypy)
- Tests (pytest)
- Smoke evaluation with MockAgent
- Report artifact upload
- Regression gate on PRs

### Insights and Regression Gate

```powershell
uv run --no-sync python -m agenteval.cli insights --db results.db
```

```powershell
uv run --no-sync python -m agenteval.cli gate --db results.db --threshold 0.05
```

`gate` compares the latest run with the one before it (or pick `--before` and `--after`). It exits
with 1 if any agent's pass rate drops by more than the threshold, or if an agent or task is missing
from the new run, and with 2 if the runs cannot be compared. The 95% range (paired bootstrap over
tasks) shows how certain the change is; it does not change pass or fail. Trial pass rates are
averaged per task first. Comparing runs assumes the task files did not change in between.

On pull requests, CI runs the example agent on the target branch and on the change, then gates them.

## Documentation

- [Sandboxing Architecture](docs/sandboxing.md) - Security trade-offs
- [LLM Judge Limitations](docs/judge_limitations.md) - Bias mitigation
- [Metrics Methodology](docs/metrics.md) - Formulas and statistics

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

MIT License - see [LICENSE](LICENSE) for details.

---

**Note**: Results in this README are from synthetic demo data using the MockAgent. Real evaluation results require running with actual agents and API keys.
## Optional: DeepEval judge score

An extra 0-1 quality score from a judge model, saved beside the checker result. The task checker alone decides pass or fail.

```powershell
uv sync --extra dev --extra dashboard --extra web --extra deepeval
```

```powershell
uv run --no-sync python -m agenteval.cli run --agents mock --tasks tasks/practice --judge ollama:llama3 --out judged.db
```

You need a running Ollama model, or `anthropic:<model>` with `ANTHROPIC_API_KEY` set (paid). Judge calls are not counted by `--max-cost`. The judge sees the prompt, input files, produced file and final answer, so with a hosted model that text leaves your computer. AgentEval turns DeepEval telemetry and `.env` loading off unless you set them yourself.

## Optional: export tasks to promptfoo

```powershell
uv run --no-sync python -m agenteval.cli export-promptfoo --tasks tasks/practice
```

This writes `promptfooconfig.yaml`. promptfoo checks a model's text reply, not the files an agent creates, so the model is asked to reply with the file content and the two scores are not comparable. Tasks that cannot be translated faithfully are listed as skipped. Running the file needs promptfoo (Node.js) and a model.
