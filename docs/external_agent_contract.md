# External agent contract

Plug your own AI in with `cli:<command>` or `http:<url>`.

## Input

A `cli:` agent receives this on standard input. An `http:` agent receives it as a POST body.

```json
{
  "task": {
    "id": "sum_numbers",
    "category": "data",
    "difficulty": "easy",
    "description": "Add up numbers from a file",
    "prompt": "Read numbers.txt ... write the total to sum.txt",
    "fixtures": [{"path": "numbers.txt", "content": "4\n8\n"}],
    "allowed_tools": ["read_file", "write_file", "finish"],
    "max_steps": 6,
    "timeout_seconds": 60
  },
  "sandbox": {"type": "local", "work_dir": "C:\\path\\to\\workspace"}
}
```

The checker and its expected answer are never sent.

## Output

Print one JSON object per line (HTTP agents may stream the same lines):

```json
{"type": "step", "step": {"step_number": 1, "tool_name": "read_file", "tool_input": {"path": "numbers.txt"}, "observation": "4 8", "timestamp": "2026-01-01T00:00:00Z"}}
{"type": "finish", "answer": "Wrote the total"}
```

- A `step` needs `step_number`, `tool_name`, `tool_input`, `observation` and `timestamp`.
  It may include `token_usage` with `input_tokens`, `output_tokens` and `total_tokens`.
- Other lines on standard output are ignored. A non-zero exit code marks the trial failed.
- Grading looks only at the files left in `work_dir`.

## Limits to know

- The agent does its own file work, so `allowed_tools` and `max_steps` are not enforced
  for external agents.
- An `http:` agent must run on the same computer, because it needs to reach `work_dir`.
- A single non-streaming HTTP response may instead be
  `{"answer": "...", "trajectory": {"steps": [...], "total_tokens": 0}}`.
