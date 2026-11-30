from pathlib import Path

import yaml
from pydantic import ValidationError

from agenteval.tasks.models import Task


class TaskLoaderError(Exception):
    """Raised when task loading fails."""

    def __init__(self, file_path: Path, field: str, message: str) -> None:
        self.file_path = file_path
        self.field = field
        self.message = message
        super().__init__(f"{file_path}:{field} - {message}")


def load_task(yaml_path: Path) -> Task:
    """Load and validate a single task from a YAML file."""
    try:
        with open(yaml_path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except FileNotFoundError:
        raise TaskLoaderError(yaml_path, "file", "File not found") from None
    except yaml.YAMLError as e:
        raise TaskLoaderError(yaml_path, "yaml", str(e)) from None

    if not isinstance(data, dict):
        raise TaskLoaderError(yaml_path, "root", "YAML must be a mapping")

    try:
        return Task(**data)
    except ValidationError as e:
        first_error = e.errors()[0]
        field = first_error["loc"][0] if first_error["loc"] else "unknown"
        msg = first_error.get("msg", "Validation error")
        raise TaskLoaderError(yaml_path, str(field), msg) from None


def load_tasks(directory: Path) -> list[Task]:
    """Load all tasks from YAML files in a directory."""
    tasks: list[Task] = []
    for yaml_file in sorted(directory.glob("*.yaml")):
        try:
            task = load_task(yaml_file)
            tasks.append(task)
        except TaskLoaderError:
            raise
        except Exception as e:
            raise TaskLoaderError(yaml_file, "validation", str(e)) from None
    return tasks
