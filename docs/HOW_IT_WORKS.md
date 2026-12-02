# How AgentEval works

AgentEval gives an AI agent small jobs, checks what the agent left behind, and scores it.

## 1. The data flow

```mermaid
flowchart TD
    Y["Task YAML (tasks/)"] --> L["Loader: validates the file"]
    L --> R["Runner: tasks x agents x trials"]
    R --> S["Sandbox: new temp folder per trial"]
    S --> A["Agent: mock, ReAct, cli: or http:"]
    A -->|tool calls| S
    A --> T["Trajectory: the list of steps"]
    T --> G["Checker: pass or fail"]
    S --> G
    G --> D[("SQLite: results.db")]
    D --> M["Metrics"]
    M --> O["Report (Markdown/HTML), web app, dashboard"]
```

1. **Task YAML.** One file describes one job: the prompt, starting files (`fixtures`),
   allowed tools, a step limit and a checker.
2. **Runner.** It makes one *trial* for every task, agent and repeat.
   6 tasks x 2 agents x 3 trials = 36 trials.
3. **Sandbox.** A fresh working folder is created for each trial.
4. **Agent.** It reads the prompt and does actions (read a file, write a file, run a command, finish).
5. **Trajectory.** The record of those actions, in order.
6. **Checker.** It looks at the sandbox and says pass or fail.
7. **SQLite.** Everything is saved in one file.
8. **Metrics and report.** Numbers are calculated from the saved rows.

Only the task checker is used for grading today. The trajectory graders and the LLM judge
exist in `agenteval/graders/` but the runner does not call them.

## 2. pass@1 and pass^k

- **pass@1** = passed trials / all trials. "How often does it succeed?"
- **pass^k** = share of tasks passed in **all** k trials. "Can I rely on it?"

An illustration (made-up numbers, only to show the arithmetic), 2 tasks, 3 trials each:

| Task | Trial 1 | Trial 2 | Trial 3 | Passed all 3? |
| --- | --- | --- | --- | --- |
| A | pass | pass | pass | yes |
| B | pass | fail | pass | no |

pass@1 = 5 / 6 = 83%. pass^3 = 1 / 2 = 50%.

## 3. Confidence intervals

You only ran a limited number of trials, so the score is an estimate. A 95% confidence
interval is a likely range for the true score. AgentEval computes it by **bootstrap**:
it redraws your trial results at random many times and sees how much the score moves.

- Narrow range: the score is fairly stable.
- Wide range: run more trials or add more tasks.
- If every trial passed (or every trial failed) the range collapses to a single point,
  such as [100%, 100%]. That does **not** mean you are certain; it is a limit of the method.
- The interval resamples single trials. Trials of the same task are alike, so the real
  uncertainty is usually larger than shown.

## 4. What the database stores

| Table | One row is | Main columns |
| --- | --- | --- |
| `runs` | One press of "Start" | start and end time, agents, task folder, sandbox, trials, git commit, status |
| `trials` | One attempt at one task | run, task, agent, trial number, seed, status, tokens, time, cost, error |
| `trajectory_steps` | One action by the agent | trial, step number, tool, input, observation, tokens |
| `grader_results` | One grader verdict | **empty today**: the runner never writes to it |

## 5. A worked example from your results.db

These are real rows from run 5 in your `results.db` (demo agents, so they prove the tool
runs, not that any AI is good).

> Warning: all five runs in that file were made **before** grading was added to the runner.
> In them, `completed` only means "the agent did not crash". Make a new run before you
> rely on any pass number.

**The run.** Run 5 used two demo agents, `mock:succeed` and `mock:fail`, with 3 trials on
6 tasks: 36 trials.

**One trial** (`trials` row 73): task `count_words`, agent `mock-succeed`, trial 0,
seed 414300, status `completed`, 0 tokens, cost 0.

**Its steps** (`trajectory_steps`):

| Step | Tool | Input | What came back |
| --- | --- | --- | --- |
| 1 | write_file | `word_count.txt`, content `done` | Successfully wrote 4 bytes |
| 2 | finish | `Task completed successfully` | Task finished |

Look closely: the file contains the word `done`, not a word count. It passes today
because the checker only asks whether `word_count.txt` exists. This is why strong
checkers matter.

**The score.** In run 5, `mock-succeed` has 18 `completed` trials out of 18 and
`mock-fail` has 18 `failed` out of 18. So their pass@1 values are 100% and 0%.

`mock-fail` trials have no saved steps, because steps are only written after an agent
returns normally.

## 6. Commands (PowerShell)

```powershell
uv sync --extra dev --extra dashboard
```

```powershell
uv run python -m agenteval.cli run --agents mock --trials 3 --out my_run.db
```

```powershell
uv run python -m agenteval.cli report --db my_run.db --output my_report.md
```

```powershell
uv run python -m agenteval.cli ui
```

## 7. Known problems

See [PHASE0_FINDINGS.md](PHASE0_FINDINGS.md).
