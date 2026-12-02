"""Plain-language explanation of a finished run: what failed and why.

Everything here is read from the results database and the task files. Nothing is
guessed by a model, so each sentence can be traced back to a recorded fact.
"""

from collections import Counter
from pathlib import Path
from typing import Any

from agenteval.storage import get_db_connection
from agenteval.storage.queries import (
    StepRecord,
    TrialRecord,
    get_grader_results,
    get_trial_results,
    get_trial_trajectory,
)
from agenteval.tasks import Task, load_tasks

PROBLEMS = {
    "missing_file": (
        "Did not create the expected file",
        "Check that the agent writes the exact file name given in the prompt.",
    ),
    "wrong_content": (
        "Created the file but the content was wrong",
        "Compare the expected and written text below. Formatting counts.",
    ),
    "check_failed": ("Did not pass the task's check", "Open a failed trial and read the reason."),
    "crashed": ("The agent crashed", "Read the error message and fix the agent first."),
    "timeout": ("Ran out of time", "Look for slow or repeated steps."),
    "unfinished": ("The trial never finished", "The run was probably stopped early. Run again."),
}


def _problem_kind(trial: TrialRecord) -> str:
    """Sort a trial that did not pass into one of the PROBLEMS."""
    if trial.status == "timeout":
        return "timeout"
    if trial.status in ("pending", "running"):
        return "unfinished"
    if trial.error_type != "GradeFailed":
        return "crashed"
    message = trial.error_message or ""
    if "does not exist" in message or "not found" in message:
        return "missing_file"
    if "differs" in message or "does not contain" in message or "does not match" in message:
        return "wrong_content"
    return "check_failed"


def _expected(task: Task | None) -> str | None:
    """Describe what the task's checker wanted, in words."""
    if task is None:
        return None
    kind, params = task.checker.type.value, task.checker.params
    path = params.get("path")
    if kind == "file_exists":
        return f"The file {path} exists"
    if kind == "file_equates":
        return f"{path} contains exactly:\n{params.get('content', '')}"
    if kind == "file_contains":
        return f"{path} contains the text:\n{params.get('content', '')}"
    if kind == "regex_match":
        return f"{path} matches the pattern:\n{params.get('pattern', '')}"
    return f"The {kind} check passes on {path}"


def _written(task: Task | None, steps: list[StepRecord]) -> str | None:
    """The last text the agent was recorded writing to the checked file, if any."""
    path = task.checker.params.get("path") if task else None
    for step in reversed(steps):
        if step.tool_name == "write_file" and step.tool_input.get("path") == path:
            return str(step.tool_input.get("content", ""))
    return None


def _find_tasks(task_dirs: list[Path]) -> dict[str, Task]:
    """Load task definitions from the first folders that have them; skip unreadable ones."""
    found: dict[str, Task] = {}
    for folder in task_dirs:
        if not folder.is_dir():
            continue
        try:
            for task in load_tasks(folder):
                found.setdefault(task.id, task)
        except Exception:  # noqa: BLE001 - a broken folder must not hide the results
            continue
    return found


def _agent_summary(name: str, trials: list[TrialRecord]) -> dict[str, Any]:
    """Pass counts for one agent."""
    by_task: dict[str, list[bool]] = {}
    for trial in trials:
        by_task.setdefault(trial.task_id, []).append(trial.status == "completed")
    passed = sum(t.status == "completed" for t in trials)
    return {
        "agent": name,
        "trials": len(trials),
        "passed": passed,
        "pass_rate": passed / len(trials),
        "tasks": len(by_task),
        "always_passed": sum(all(r) for r in by_task.values()),
        "flaky": sorted(t for t, r in by_task.items() if any(r) and not all(r)),
    }


def _add_judge_scores(agents: list[dict[str, Any]], results: list[dict[str, Any]]) -> None:
    """Average each agent's extra judge score, counting judge errors separately."""
    for agent in agents:
        mine = [r for r in results if r["agent"] == agent["agent"]]
        scores = [r["score"] for r in mine if r["score"] is not None]
        agent["judge_score"] = sum(scores) / len(scores) if scores else None
        agent["judge_scored"] = len(scores)
        agent["judge_errors"] = len(mine) - len(scores)


def _judge_lines(agents: list[dict[str, Any]]) -> list[str]:
    lines = []
    for a in agents:
        if a["judge_score"] is not None:
            lines.append(
                f"Extra judge score for {a['agent']}: {a['judge_score']:.2f} out of 1 "
                f"({a['judge_scored']} trials). It does not change pass or fail."
            )
        if a["judge_errors"]:
            lines.append(f"The judge failed on {a['judge_errors']} trials of {a['agent']}.")
    return lines


def _problem_group(kind: str, failures: list[dict[str, Any]]) -> dict[str, Any]:
    """One failure pattern, with the recorded trials that support it."""
    mine = [f for f in failures if f["kind"] == kind]
    messages = Counter(str(f["reason"]) for f in mine if f["reason"])
    return {
        "kind": kind,
        "title": PROBLEMS[kind][0],
        "advice": PROBLEMS[kind][1],
        "count": len(mine),
        "tasks": sorted({f["task"] for f in mine}),
        "common_message": messages.most_common(1)[0][0] if messages else None,
        "examples": [f"{f['task']} ({f['agent']}, trial {f['trial']})" for f in mine[:3]],
    }


def _headlines(agents: list[dict[str, Any]], groups: list[dict[str, Any]]) -> list[str]:
    """The few sentences a reader should see first."""
    lines = []
    for a in agents:
        lines.append(
            f"{a['agent']} passed {a['passed']} of {a['trials']} trials ({a['pass_rate']:.0%}). "
            f"It solved {a['always_passed']} of {a['tasks']} tasks every time."
        )
        if a["flaky"]:
            lines.append(f"{a['agent']} was inconsistent on: {', '.join(a['flaky'])}.")
    if groups:
        top = groups[0]
        lines.append(f"Most common problem: {top['title'].lower()} ({top['count']} trials).")
    elif agents:
        lines.append("No failures in this run.")
    return lines


def build_insights(db_path: str | Path, run_id: int, task_dirs: list[Path]) -> dict[str, Any]:
    """Summarise one run as plain data that a web page or CLI can display."""
    conn = get_db_connection(db_path)
    try:
        trials = get_trial_results(conn, run_id)
        judged = get_grader_results(conn, run_id)
        tasks = _find_tasks(task_dirs)
        failures: list[dict[str, Any]] = []
        for trial in trials:
            if trial.status == "completed":
                continue
            task = tasks.get(trial.task_id)
            steps = get_trial_trajectory(conn, trial.id)
            failures.append(
                {
                    "task": trial.task_id,
                    "agent": trial.agent_name,
                    "trial": trial.trial_index + 1,
                    "kind": _problem_kind(trial),
                    "reason": trial.error_message,
                    "error_type": trial.error_type,
                    "expected": _expected(task),
                    "written": _written(task, steps),
                    "steps": [
                        {
                            "tool": s.tool_name,
                            "input": s.tool_input,
                            "observation": s.observation[:1000],
                        }
                        for s in steps
                    ],
                }
            )
    finally:
        conn.close()

    names = sorted({t.agent_name for t in trials})
    agents = [_agent_summary(n, [t for t in trials if t.agent_name == n]) for n in names]
    _add_judge_scores(agents, judged)
    counts: Counter[str] = Counter(f["kind"] for f in failures)
    groups = [_problem_group(kind, failures) for kind, _ in counts.most_common()]
    return {
        "run_id": run_id,
        "headlines": _headlines(agents, groups) + _judge_lines(agents),
        "agents": agents,
        "problems": groups,
        "failures": failures,
    }
