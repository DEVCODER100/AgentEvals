from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ToolName(StrEnum):
    READ_FILE = "read_file"
    WRITE_FILE = "write_file"
    LIST_DIR = "list_dir"
    RUN_SHELL = "run_shell"
    FINISH = "finish"


class FixtureFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    content: str


class CheckerType(StrEnum):
    FILE_EXISTS = "file_exists"
    FILE_CONTAINS = "file_contains"
    FILE_EQUATES = "file_equates"
    REGEX_MATCH = "regex_match"
    COMMAND_EXIT_CODE = "command_exit_code"
    CSV_EQUALS = "csv_equals"
    JSON_SCHEMA = "json_schema"


class Checker(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: CheckerType
    params: dict[str, Any] = Field(default_factory=dict)


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    category: str
    difficulty: str
    description: str
    prompt: str
    fixtures: list[FixtureFile] = Field(default_factory=list)
    allowed_tools: list[ToolName] = Field(default_factory=list)
    max_steps: int = Field(default=10, ge=1)
    timeout_seconds: int = Field(default=120, ge=1)
    checker: Checker


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_number: int
    tool_name: str
    tool_input: dict[str, Any]
    observation: str
    token_usage: dict[str, int] = Field(default_factory=dict)
    timestamp: str


class ToolCall(BaseModel):
    tool_name: str
    tool_input: dict[str, Any]


class Trajectory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: list[Step] = Field(default_factory=list)
    final_answer: str = ""
    total_tokens: int = 0
    total_time: float = 0.0


class TrialResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    agent_name: str
    trial_index: int
    seed: int | None = None
    success: bool
    steps_taken: int
    trajectory: Trajectory
    grader_result: dict[str, Any] = Field(default_factory=dict)
    error_type: str | None = None
    error_message: str | None = None


class GraderResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checker_type: CheckerType
    passed: bool
    score: float = 1.0
    reasons: list[str] = Field(default_factory=list)
