# Phase 0 findings

Checked on 2026-12-02. "Verified" means it was run or seen directly. "From code" means it
was found by reading the code and has not been run against a live service.

## Health check

| Check | Result |
| --- | --- |
| `pytest -q` | 136 passed, 1 skipped |
| `mypy agenteval` | clean |
| `mypy .` (what CI runs) | 73 errors in 5 files, so CI fails |
| `ruff check` | 42 long-line errors, so CI fails |
| Mock run, 2 agents, 3 trials | succeed 18/18, fail 0/18; report generated |

## Serious: fix before plugging in a real AI

| # | Problem | How known |
| --- | --- | --- |
| 1 | The Anthropic agent cannot work: no user message is sent, tool results are not converted to Anthropic's format, and tool arguments arrive as an object but are parsed as text. | From code |
| 2 | The Ollama agent likely drops every tool call (it requires a `type` field), parses arguments as text, and reads token counts from the wrong place. | From code |
| 3 | `cli:` and `http:` agents are sent the checker, including expected answers. Your AI can see the answer key. | From code |
| 4 | The local sandbox is not a security boundary: file paths can leave the workspace, and shell commands run on your PC with your environment variables, API keys included. | Path escape verified; shell from code |
| 5 | No task has starting files, so the inputs the prompts mention do not exist. | Verified |
| 6 | Every task checker is `file_exists`, so a wrong answer passes. | Verified for multi_step_calc, convert_json and stored run data; others from earlier inspection |

## Important

| # | Problem | How known |
| --- | --- | --- |
| 7 | Seeds use Python `hash()`, which changes on every start, so runs are not reproducible. | Verified |
| 8 | `timeout_seconds` is never enforced for a trial. | From code |
| 9 | A trial that crashes saves no steps, so you cannot see why it failed. | Verified |
| 10 | `grader_results` is never written; trajectory graders and the LLM judge are not used. | Verified (table is empty) |
| 11 | `cli:` commands are split in a way that removes Windows backslashes. | From code |
| 12 | Confidence intervals resample trials rather than tasks, so they are too narrow. | From code |
| 13 | Old rows in `results.db` were never graded. | Verified (run dates) |

## Documentation (your list of weak spots)

| Item | Result |
| --- | --- |
| Only 6 tasks | Confirmed |
| Weak checkers | Confirmed, see 5 and 6 |
| `docs/external_agent_contract.md` | Missing, README links to it |
| `docs/metrics.md` | Missing, README links to it |
| `tasks/sample` | Does not exist, README uses it |
| Code fences in README | To be checked line by line when the README is fixed |
| Old Anthropic model name | Confirmed in README, runner default and CLI help |

## Other

- `Dockerfile` and `docker-compose.yml` start the old dashboard, not the new app. Docker is
  not installed here, so neither was tested.
- `examples/mock_run_report.md` predates grading and should be regenerated.

## Update after Phase 1

This table records the state before Phase 1. Fixed since: real-model agent loop and message formats (tested only against fake servers), checker no longer sent to external agents, file-tool path escape, secrets removed from sandbox shell environment, repeatable seeds.

Still open: timeouts not enforced, grader_results never written, confidence intervals resample trials rather than tasks, local shell commands unrestricted, ruff line-length errors that would fail CI.
