"""Write a promptfoo config from AgentEval tasks. No extra Python package is needed.

The export is a partial match, on purpose and out loud. AgentEval checks the files an
agent leaves behind; promptfoo checks a model's text reply. So the model is asked to
reply with the file's content, and checks that cannot be expressed that way are
skipped with a reason instead of being weakened.
"""

from pathlib import Path
from typing import Any

import yaml

from agenteval.tasks import Task
from agenteval.tasks.models import CheckerType

# Mirrors how AgentEval compares exact content: trailing whitespace and CRLF are ignored.
TRIM = "output.split(/\\r?\\n/).map((line) => line.trimEnd()).join('\\n').trimEnd()"

# checker type -> (promptfoo assertion type, checker parameter holding the expected value)
ASSERTIONS = {
    CheckerType.FILE_EQUATES: ("equals", "content"),
    CheckerType.FILE_CONTAINS: ("contains", "content"),
    CheckerType.REGEX_MATCH: ("regex", "pattern"),
}


def _question(task: Task) -> str:
    """The task as a single message: instructions, input files and how to reply."""
    path = task.checker.params["path"]
    files = "".join(f"\n--- file: {f.path}\n{f.content}" for f in task.fixtures)
    return (
        f"{task.prompt.rstrip()}\n{files}\n---\n"
        f"You cannot use files or tools. Reply with only the exact content that {path} "
        "should have, with no explanation and no code block."
    )


def _skip_reason(task: Task) -> str | None:
    """Why this task cannot be exported faithfully, or None if it can."""
    if task.checker.type not in ASSERTIONS:
        return f"promptfoo cannot run the '{task.checker.type.value}' check on a text reply"
    _, key = ASSERTIONS[task.checker.type]
    expected = task.checker.params.get(key)
    if not task.checker.params.get("path") or not isinstance(expected, str):
        return f"the check has no 'path' and text '{key}'"
    if key == "content":
        expected = expected.rstrip()
    elif "(?P" in expected or "(?i" in expected or "\\Z" in expected:
        return "the pattern uses Python-only syntax"
    texts = (_question(task), expected)
    # promptfoo treats these as template code, which would change the text.
    if any(mark in text for text in texts for mark in ("{{", "{%", "{#")):
        return "the text contains template markers"
    if expected.startswith("file://"):
        return "promptfoo would read the expected value as a file"
    return None


def _test_case(task: Task) -> dict[str, Any]:
    kind, key = ASSERTIONS[task.checker.type]
    expected = str(task.checker.params[key])
    if kind == "equals":
        expected = "\n".join(line.rstrip() for line in expected.splitlines()).rstrip()
    return {
        "description": task.id,
        "vars": {"task": _question(task)},
        "assert": [{"type": kind, "value": expected}],
    }


def build_config(tasks: list[Task], provider: str) -> tuple[dict[str, Any], dict[str, str]]:
    """Return the config and the skipped task ids with their reasons."""
    skipped = {t.id: reason for t in tasks if (reason := _skip_reason(t))}
    config = {
        "description": "Text-reply version of AgentEval tasks",
        "prompts": ["{{task}}"],
        "providers": [provider],
        "defaultTest": {"options": {"transform": TRIM}},
        "tests": [_test_case(t) for t in tasks if t.id not in skipped],
    }
    return config, skipped


def write_config(
    tasks: list[Task], provider: str, output: Path, overwrite: bool = False
) -> tuple[int, dict[str, str]]:
    """Write the YAML file. Returns how many tasks were exported and which were not."""
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} already exists. Use --force to replace it.")
    config, skipped = build_config(tasks, provider)
    if not config["tests"]:
        raise ValueError("None of these tasks can be exported to promptfoo")
    header = (
        "# Exported by AgentEval. This tests a model's text reply, not an agent's files,\n"
        "# so scores here are not comparable with AgentEval scores.\n"
    )
    body = yaml.safe_dump(config, sort_keys=False, allow_unicode=True, width=100)
    output.write_text(header + body, encoding="utf-8")
    return len(config["tests"]), skipped
