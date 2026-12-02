# Your agent

`agent.py` is a small rule-based agent. It is free and offline.

## Run it (PowerShell, from the project folder)

```powershell
uv run --no-sync python -m agenteval.cli run --agents "cli:python examples/my_agent/agent.py" --tasks tasks/practice --trials 1 --out my_agent.db
```

```powershell
uv run --no-sync python -m agenteval.cli report --db my_agent.db --output my_agent_report.md
```

It knows 4 of the 12 practice tasks, so the others fail. That is intentional.

## Improve it

1. Open the report and look at a failed task.
2. Read that task in `tasks/practice/`.
3. Add a skill function in `agent.py` and register it in `SKILLS`.
4. Run again into the same database and compare the new run with the old one.

Writing rules for known tasks only teaches you the tool. To test a real AI, replace the
body of `solve` with a call to your model, and then add new tasks it has never seen.

## Rules

- Work only inside the sandbox folder you are given. The local sandbox does not stop you.
- Never put API keys in this file. Read them from environment variables.
- The full input and output format is in `docs/external_agent_contract.md`.
