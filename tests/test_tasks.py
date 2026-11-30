from pathlib import Path

import pytest

from agenteval.tasks import load_tasks
from agenteval.tasks.loader import TaskLoaderError, load_task
from agenteval.tasks.models import Checker, CheckerType, FixtureFile


class TestFixtureFile:
    def test_valid_fixture(self) -> None:
        fixture = FixtureFile(path="test.txt", content="hello")
        assert fixture.path == "test.txt"
        assert fixture.content == "hello"


class TestTask:
    def test_valid_task(self, tmp_path: Path) -> None:
        yaml_content = """
id: test_task
category: file_ops
difficulty: easy
description: Test task
prompt: Run a command
allowed_tools:
  - read_file
  - write_file
max_steps: 5
timeout_seconds: 30
checker:
  type: file_exists
  params:
    path: output.txt
"""
        yaml_file = tmp_path / "test_task.yaml"
        yaml_file.write_text(yaml_content)

        task = load_task(yaml_file)
        assert task.id == "test_task"
        assert task.category == "file_ops"
        assert task.difficulty == "easy"
        assert task.description == "Test task"
        assert task.max_steps == 5
        assert task.timeout_seconds == 30
        assert task.checker.type == CheckerType.FILE_EXISTS
        assert "output.txt" in task.checker.params["path"]

    def test_missing_required_field(self, tmp_path: Path) -> None:
        yaml_content = """
id: test_task
category: file_ops
difficulty: easy
prompt: |
  Test prompt
allowed_tools:
  - read_file
checker:
  type: file_exists
  params:
    path: output.txt
"""
        yaml_file = tmp_path / "missing_desc.yaml"
        yaml_file.write_text(yaml_content)

        with pytest.raises(TaskLoaderError) as exc_info:
            load_task(yaml_file)

        assert exc_info.value.field == "description"

    def test_default_values(self, tmp_path: Path) -> None:
        yaml_content = """
id: default_task
category: reasoning
difficulty: medium
description: Test defaults
prompt: A prompt
checker:
  type: file_exists
  params:
    path: out.txt
"""
        yaml_file = tmp_path / "defaults.yaml"
        yaml_file.write_text(yaml_content)

        task = load_task(yaml_file)
        assert task.max_steps == 10
        assert task.timeout_seconds == 120
        assert task.fixtures == []
        assert task.allowed_tools == []


class TestTaskLoader:
    def test_load_multiple_tasks(self, tmp_path: Path) -> None:
        for i in range(3):
            yaml_file = tmp_path / f"task{i}.yaml"
            yaml_file.write_text(
                f"id: task{i}\n"
                "category: test\n"
                "difficulty: easy\n"
                "description: Task {i}\n"
                "prompt: Prompt\n"
                "checker:\n"
                "  type: file_exists\n"
                "  params:\n"
                "    path: out{i}.txt\n"
            )

        tasks = load_tasks(tmp_path)
        assert len(tasks) == 3
        assert [t.id for t in tasks] == ["task0", "task1", "task2"]

    def test_load_tasks_with_invalid_yaml(self, tmp_path: Path) -> None:
        valid_file = tmp_path / "valid.yaml"
        valid_file.write_text(
            "id: valid\n"
            "category: test\n"
            "difficulty: easy\n"
            "description: Valid task\n"
            "prompt: Prompt\n"
            "checker:\n"
            "  type: file_exists\n"
            "  params:\n"
            "    path: out.txt\n"
        )

        invalid_file = tmp_path / "invalid.yaml"
        invalid_file.write_text("id: invalid\n[broken yaml")

        with pytest.raises(TaskLoaderError):
            _ = load_tasks(tmp_path)

    def test_wrong_type_for_max_steps(self, tmp_path: Path) -> None:
        yaml_content = """
id: bad_type_task
category: test
difficulty: easy
description: Bad type test
prompt: Prompt
max_steps: "not_a_number"
checker:
  type: file_exists
  params:
    path: out.txt
"""
        yaml_file = tmp_path / "bad_type.yaml"
        yaml_file.write_text(yaml_content)

        with pytest.raises(TaskLoaderError):
            load_task(yaml_file)


class TestDuplicateTaskIds:
    def test_duplicate_task_ids_are_allowed(self, tmp_path: Path) -> None:
        for i in range(2):
            yaml_file = tmp_path / f"task{i}.yaml"
            yaml_file.write_text(
                "id: duplicate_id\n"
                "category: test\n"
                "difficulty: easy\n"
                f"description: Task {i}\n"
                "prompt: Prompt\n"
                "checker:\n"
                "  type: file_exists\n"
                "  params:\n"
                f"    path: out{i}.txt\n"
            )

        tasks = load_tasks(tmp_path)
        assert len(tasks) == 2
        assert all(t.id == "duplicate_id" for t in tasks)


class TestChecker:
    def test_checker_params_can_be_any(self) -> None:
        checker = Checker(
            type=CheckerType.FILE_EXISTS, params={"path": "test.txt", "optional": True}
        )
        assert checker.params["path"] == "test.txt"
        assert checker.params["optional"] is True
