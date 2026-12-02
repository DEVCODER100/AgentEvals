"""YOUR AI goes here. A small rule-based agent you can edit and learn from.

How AgentEval talks to this file:
  1. It sends one JSON object on standard input: {"task": ..., "sandbox": ...}
  2. You work only inside the folder sandbox["work_dir"].
  3. You print one JSON object per line: a "step" for each action, then "finish".

It uses no AI model, no network and no API key. It only knows a few kinds of task, so
it fails the others on purpose. Your job: add skills in `solve` (or call your model
there) and watch the score go up.
"""

import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class Workspace:
    """File access inside the sandbox that also reports each action to AgentEval."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.step_number = 0

    def _report(self, tool: str, tool_input: dict[str, Any], observation: str) -> None:
        self.step_number += 1
        step = {
            "step_number": self.step_number,
            "tool_name": tool,
            "tool_input": tool_input,
            "observation": observation,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        print(json.dumps({"type": "step", "step": step}))

    def read(self, name: str) -> str:
        text = (self.folder / name).read_text(encoding="utf-8")
        self._report("read_file", {"path": name}, text[:500])
        return text

    def write(self, name: str, content: str) -> None:
        (self.folder / name).write_text(content, encoding="utf-8")
        self._report("write_file", {"path": name, "content": content}, "written")


# ---- Skills. Each one handles one kind of task. Add your own here. ----


def count_words(ws: Workspace) -> None:
    ws.write("word_count.txt", str(len(ws.read("input.txt").split())))


def sum_numbers(ws: Workspace) -> None:
    ws.write("sum.txt", str(sum(int(x) for x in ws.read("numbers.txt").split())))


def sort_numbers(ws: Workspace) -> None:
    numbers = sorted(int(x) for x in ws.read("numbers.txt").split())
    ws.write("sorted.txt", "\n".join(str(n) for n in numbers))


def uppercase(ws: Workspace) -> None:
    ws.write("upper.txt", ws.read("name.txt").strip().upper())


# The output file named in the prompt decides which skill to use.
SKILLS: dict[str, Callable[[Workspace], None]] = {
    "word_count.txt": count_words,
    "sum.txt": sum_numbers,
    "sorted.txt": sort_numbers,
    "upper.txt": uppercase,
}


def solve(prompt: str, ws: Workspace) -> str:
    """Pick a skill for the prompt. Replace this with a call to your own AI."""
    for output_file, skill in SKILLS.items():
        if output_file in prompt:
            skill(ws)
            return f"Wrote {output_file}"
    return "I do not know how to do this task yet"


def main() -> None:
    request = json.load(sys.stdin)
    ws = Workspace(Path(request["sandbox"]["work_dir"]))
    answer = solve(request["task"]["prompt"], ws)
    print(json.dumps({"type": "finish", "answer": answer}))


if __name__ == "__main__":
    main()
