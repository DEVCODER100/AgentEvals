"""Common grader base class and implementations."""

import csv
import hashlib
import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from agenteval.agents.models import AgentSandbox
from agenteval.tasks.models import (
    CheckerType,
    Task,
    Trajectory,
)
from agenteval.tasks.models import (
    GraderResult as TaskGraderResult,
)


class Grader(ABC):
    """Abstract base class for graders."""

    @abstractmethod
    def grade(
        self, task: Task, trajectory: Trajectory, sandbox: AgentSandbox | None = None
    ) -> TaskGraderResult:
        """Grade a trajectory against a task.

        Args:
            task: The task that was executed.
            trajectory: The agent's trajectory.
            sandbox: Optional sandbox to inspect final state.

        Returns:
            GraderResult with pass/fail, score, and reasons.
        """
        pass


def _normalise_text(text: str) -> str:
    """Drop trailing whitespace per line and at the end of the file."""
    return "\n".join(line.rstrip() for line in str(text).splitlines()).rstrip()


class DeterministicGrader(Grader):
    """Grader that uses the task's built-in checker for deterministic evaluation."""

    def grade(
        self, task: Task, trajectory: Trajectory, sandbox: AgentSandbox | None = None
    ) -> TaskGraderResult:
        """Grade using the task's checker.

        Args:
            task: The task with checker configuration.
            trajectory: The agent's trajectory.
            sandbox: Optional sandbox to inspect final file system state.

        Returns:
            GraderResult based on checker evaluation.
        """
        checker = task.checker
        reasons = []
        passed = False
        score = 0.0

        if checker.type == CheckerType.FILE_EXISTS:
            path = checker.params.get("path", "output.txt")
            if sandbox:
                try:
                    sandbox.sandbox.read_file(path)
                    passed = True
                    score = 1.0
                    reasons.append(f"File '{path}' exists")
                except FileNotFoundError:
                    reasons.append(f"File '{path}' does not exist")
                except Exception as e:
                    reasons.append(f"Error checking file '{path}': {e}")
            else:
                reasons.append("No sandbox provided for file inspection")

        elif checker.type == CheckerType.FILE_CONTAINS:
            path = checker.params.get("path", "output.txt")
            expected = checker.params.get("content", "")
            if sandbox:
                try:
                    content = sandbox.sandbox.read_file(path)
                    if expected in content:
                        passed = True
                        score = 1.0
                        reasons.append(f"File '{path}' contains expected content")
                    else:
                        reasons.append(f"File '{path}' does not contain '{expected}'")
                except FileNotFoundError:
                    reasons.append(f"File '{path}' does not exist")
                except Exception as e:
                    reasons.append(f"Error reading file '{path}': {e}")
            else:
                reasons.append("No sandbox provided for file inspection")

        elif checker.type == CheckerType.FILE_EQUATES:
            path = checker.params.get("path", "output.txt")
            expected = checker.params.get("content", "")
            if sandbox:
                try:
                    content = sandbox.sandbox.read_file(path)
                    # Ignore line-ending and trailing-space differences, not content.
                    if _normalise_text(content) == _normalise_text(expected):
                        passed = True
                        score = 1.0
                        reasons.append(f"File '{path}' matches expected content exactly")
                    else:
                        reasons.append(f"File '{path}' content differs from expected")
                        if expected and content:
                            score = len(set(expected) & set(content)) / len(
                                set(expected) | set(content)
                            )
                except FileNotFoundError:
                    reasons.append(f"File '{path}' does not exist")
                except Exception as e:
                    reasons.append(f"Error reading file '{path}': {e}")
            else:
                reasons.append("No sandbox provided for file inspection")

        elif checker.type == CheckerType.REGEX_MATCH:
            path = checker.params.get("path", "output.txt")
            pattern = checker.params.get("pattern", "")
            if sandbox:
                try:
                    content = sandbox.sandbox.read_file(path)
                    if re.search(pattern, content):
                        passed = True
                        score = 1.0
                        reasons.append(f"File '{path}' matches regex pattern")
                    else:
                        reasons.append(f"File '{path}' does not match regex pattern '{pattern}'")
                except FileNotFoundError:
                    reasons.append(f"File '{path}' does not exist")
                except Exception as e:
                    reasons.append(f"Error reading file '{path}': {e}")
            else:
                reasons.append("No sandbox provided for file inspection")

        elif checker.type == CheckerType.COMMAND_EXIT_CODE:
            path = checker.params.get("path", "script.sh")
            expected_code = checker.params.get("code", 0)
            if sandbox:
                try:
                    result = sandbox.sandbox.execute(f"bash {path}")
                    actual_code = result["exit_code"]
                    if actual_code == expected_code:
                        passed = True
                        score = 1.0
                        reasons.append(f"Script exited with code {expected_code}")
                    else:
                        reasons.append(
                            f"Script exited with code {actual_code}, expected {expected_code}"
                        )
                except Exception as e:
                    reasons.append(f"Error running script '{path}': {e}")
            else:
                reasons.append("No sandbox provided for command execution")

        elif checker.type == CheckerType.CSV_EQUALS:
            path = checker.params.get("path", "output.csv")
            expected_path = checker.params.get("expected_path", "expected.csv")
            tolerance = checker.params.get("tolerance", 0.0)
            ignore_order = checker.params.get("ignore_order", False)
            if sandbox:
                try:
                    actual_content = sandbox.sandbox.read_file(path)
                    expected_content = sandbox.sandbox.read_file(expected_path)
                    passed, score, msg = self._compare_csv(
                        actual_content, expected_content, tolerance, ignore_order
                    )
                    reasons.append(msg)
                except FileNotFoundError as e:
                    reasons.append(f"File not found: {e}")
                except Exception as e:
                    reasons.append(f"Error comparing CSV files: {e}")
            else:
                reasons.append("No sandbox provided for CSV comparison")

        elif checker.type == CheckerType.JSON_SCHEMA:
            path = checker.params.get("path", "output.json")
            schema = checker.params.get("schema")
            schema_path = checker.params.get("schema_path")
            if sandbox:
                try:
                    content = sandbox.sandbox.read_file(path)
                    data = json.loads(content)

                    # Get schema from params or file
                    if schema is None and schema_path:
                        schema_content = sandbox.sandbox.read_file(schema_path)
                        schema = json.loads(schema_content)

                    if schema is None:
                        reasons.append("No schema provided for JSON schema validation")
                    else:
                        passed, score, msg = self._validate_json_schema(data, schema)
                        reasons.append(msg)
                except FileNotFoundError as e:
                    reasons.append(f"File not found: {e}")
                except json.JSONDecodeError as e:
                    reasons.append(f"Invalid JSON in file: {e}")
                except Exception as e:
                    reasons.append(f"Error validating JSON schema: {e}")
            else:
                reasons.append("No sandbox provided for JSON schema validation")

        return TaskGraderResult(
            checker_type=checker.type,
            passed=passed,
            score=score,
            reasons=reasons,
        )

    def _compare_csv(
        self,
        actual: str,
        expected: str,
        tolerance: float = 0.0,
        ignore_order: bool = False,
    ) -> tuple[bool, float, str]:
        """Compare two CSV strings with optional tolerance and ordering."""
        try:
            actual_rows = list(csv.reader(actual.strip().splitlines()))
            expected_rows = list(csv.reader(expected.strip().splitlines()))

            if len(actual_rows) != len(expected_rows):
                return (
                    False,
                    0.0,
                    f"Row count mismatch: actual {len(actual_rows)}, expected {len(expected_rows)}",
                )

            if ignore_order:
                actual_rows = sorted(actual_rows)
                expected_rows = sorted(expected_rows)

            total_cells = 0
            matching_cells = 0
            mismatches = []

            for i, (act_row, exp_row) in enumerate(zip(actual_rows, expected_rows, strict=False)):
                if len(act_row) != len(exp_row):
                    mismatches.append(f"Row {i}: column count mismatch")
                    continue

                for j, (act_cell, exp_cell) in enumerate(zip(act_row, exp_row, strict=False)):
                    total_cells += 1
                    # Try numeric comparison with tolerance
                    try:
                        act_num = float(act_cell)
                        exp_num = float(exp_cell)
                        if abs(act_num - exp_num) <= tolerance:
                            matching_cells += 1
                        else:
                            mismatches.append(
                                f"Row {i}, Col {j}: {act_cell} != {exp_cell} "
                                f"(tolerance={tolerance})"
                            )
                    except ValueError:
                        # String comparison
                        if act_cell == exp_cell:
                            matching_cells += 1
                        else:
                            mismatches.append(f"Row {i}, Col {j}: '{act_cell}' != '{exp_cell}'")

            if total_cells == 0:
                return True, 1.0, "Both CSVs empty"

            score = matching_cells / total_cells
            passed = len(mismatches) == 0

            if passed:
                return True, 1.0, f"CSV matches exactly ({total_cells} cells)"
            else:
                msg = f"CSV mismatch: {len(mismatches)}/{total_cells} cells differ"
                if mismatches:
                    msg += f"; first few: {'; '.join(mismatches[:5])}"
                return False, score, msg

        except Exception as e:
            return False, 0.0, f"CSV comparison error: {e}"

    def _validate_json_schema(self, data: Any, schema: dict[str, Any]) -> tuple[bool, float, str]:
        """Validate JSON data against a schema."""
        try:
            from jsonschema import Draft7Validator

            validator = Draft7Validator(schema)
            errors = list(validator.iter_errors(data))

            if not errors:
                return True, 1.0, "JSON validates against schema"

            error_messages = []
            for error in errors[:5]:  # Show first 5 errors
                path = " -> ".join(str(p) for p in error.path) if error.path else "root"
                error_messages.append(f"{path}: {error.message}")

            return False, 0.0, f"JSON schema validation failed: {'; '.join(error_messages)}"

        except ImportError:
            # Fallback without jsonschema library
            try:
                self._basic_json_validation(data, schema)
                return (
                    True,
                    0.8,
                    "JSON structure matches schema (basic validation, "
                    "install jsonschema for full validation)",
                )
            except Exception as e:
                return False, 0.0, f"JSON schema validation error: {e}"
        except Exception as e:
            return False, 0.0, f"JSON schema validation error: {e}"

    def _basic_json_validation(self, data: Any, schema: dict[str, Any]) -> None:
        """Basic JSON schema validation without jsonschema library."""
        if "type" in schema:
            expected_type = schema["type"]
            if expected_type == "object" and not isinstance(data, dict):
                raise ValueError(f"Expected object, got {type(data).__name__}")
            elif expected_type == "array" and not isinstance(data, list):
                raise ValueError(f"Expected array, got {type(data).__name__}")
            elif expected_type == "string" and not isinstance(data, str):
                raise ValueError(f"Expected string, got {type(data).__name__}")
            elif expected_type == "number" and not isinstance(data, (int, float)):
                raise ValueError(f"Expected number, got {type(data).__name__}")
            elif expected_type == "boolean" and not isinstance(data, bool):
                raise ValueError(f"Expected boolean, got {type(data).__name__}")
            elif expected_type == "null" and data is not None:
                raise ValueError(f"Expected null, got {type(data).__name__}")

        if isinstance(data, dict) and "properties" in schema:
            required = schema.get("required", [])
            for key in required:
                if key not in data:
                    raise ValueError(f"Missing required property: {key}")

            for key, value in data.items():
                if key in schema.get("properties", {}):
                    self._basic_json_validation(value, schema["properties"][key])

        if isinstance(data, list) and "items" in schema:
            for item in data:
                self._basic_json_validation(item, schema["items"])


class TrajectoryGrader(Grader):
    """Grader that compares trajectories against expected patterns."""

    def __init__(
        self, expected_steps: list[dict[str, Any]] | None = None, allow_extra_steps: bool = True
    ):
        """Initialize trajectory grader.

        Args:
            expected_steps: List of expected step patterns. Each step can specify:
                - tool_name: Expected tool name
                - tool_input: Expected tool input (partial match)
                - observation_contains: String that should be in observation
            allow_extra_steps: If True, extra steps beyond expected are allowed.
        """
        self.expected_steps = expected_steps or []
        self.allow_extra_steps = allow_extra_steps

    def grade(
        self, task: Task, trajectory: Trajectory, sandbox: AgentSandbox | None = None
    ) -> TaskGraderResult:
        """Grade trajectory against expected step patterns.

        Args:
            task: The task (unused, for interface compatibility).
            trajectory: The agent's trajectory.
            sandbox: Optional sandbox (unused).

        Returns:
            GraderResult with trajectory comparison results.
        """
        reasons = []
        passed = True
        score = 1.0

        if not self.expected_steps:
            reasons.append("No expected steps defined, trajectory not checked")
            return TaskGraderResult(
                checker_type=CheckerType.FILE_EXISTS,
                passed=True,
                score=1.0,
                reasons=reasons,
            )

        actual_steps = trajectory.steps

        if len(actual_steps) < len(self.expected_steps):
            passed = False
            score = len(actual_steps) / len(self.expected_steps) if self.expected_steps else 0.0
            reasons.append(
                f"Trajectory has {len(actual_steps)} steps, "
                f"expected at least {len(self.expected_steps)}"
            )
            return TaskGraderResult(
                checker_type=CheckerType.FILE_EXISTS,
                passed=passed,
                score=score,
                reasons=reasons,
            )

        if not self.allow_extra_steps and len(actual_steps) > len(self.expected_steps):
            passed = False
            score = 0.8
            reasons.append(
                f"Trajectory has {len(actual_steps)} steps, "
                f"expected exactly {len(self.expected_steps)}"
            )

        matched = 0
        for i, (expected, actual) in enumerate(
            zip(self.expected_steps, actual_steps, strict=False)
        ):
            step_passed = True

            if "tool_name" in expected and expected["tool_name"] != actual.tool_name:
                step_passed = False
                reasons.append(
                    f"Step {i}: expected tool '{expected['tool_name']}', got '{actual.tool_name}'"
                )

            if "tool_input" in expected:
                expected_input = expected["tool_input"]
                for key, value in expected_input.items():
                    if key not in actual.tool_input or actual.tool_input[key] != value:
                        step_passed = False
                        reasons.append(
                            f"Step {i}: tool_input[{key}] expected '{value}', "
                            f"got '{actual.tool_input.get(key)}'"
                        )
                        break

            if "observation_contains" in expected:
                if expected["observation_contains"] not in actual.observation:
                    step_passed = False
                    reasons.append(
                        f"Step {i}: observation does not contain "
                        f"'{expected['observation_contains']}'"
                    )

            if step_passed:
                matched += 1
                reasons.append(f"Step {i}: matched expected pattern")
            else:
                passed = False

        if self.expected_steps:
            final_score = matched / len(self.expected_steps)
            if not self.allow_extra_steps and len(actual_steps) > len(self.expected_steps):
                score = max(0.0, final_score - 0.2)
            else:
                score = final_score
        else:
            score = 1.0

        return TaskGraderResult(
            checker_type=CheckerType.FILE_EXISTS,
            passed=passed,
            score=score,
            reasons=reasons,
        )


class StepBudgetGrader(Grader):
    """Grader that checks if the agent stayed within the step budget."""

    def __init__(self, max_steps: int | None = None):
        """Initialize step budget grader.

        Args:
            max_steps: Maximum allowed steps. If None, uses task.max_steps.
        """
        self.max_steps = max_steps

    def grade(
        self, task: Task, trajectory: Trajectory, sandbox: AgentSandbox | None = None
    ) -> TaskGraderResult:
        """Grade based on step budget compliance.

        Args:
            task: The task.
            trajectory: The agent's trajectory.
            sandbox: Optional sandbox (unused).

        Returns:
            GraderResult indicating if step budget was exceeded.
        """
        max_allowed = self.max_steps if self.max_steps is not None else task.max_steps
        steps_taken = len(trajectory.steps)

        if steps_taken <= max_allowed:
            return TaskGraderResult(
                checker_type=CheckerType.FILE_EXISTS,
                passed=True,
                score=1.0,
                reasons=[f"Step budget respected: {steps_taken}/{max_allowed} steps used"],
            )
        else:
            # Penalty increases with how much over budget
            overage = steps_taken - max_allowed
            penalty = min(0.5, overage * 0.1)
            score = max(0.0, 1.0 - penalty)
            return TaskGraderResult(
                checker_type=CheckerType.FILE_EXISTS,
                passed=False,
                score=score,
                reasons=[
                    f"Step budget exceeded: {steps_taken}/{max_allowed} steps used ({overage} over)"
                ],
            )


class ForbiddenCommandGrader(Grader):
    """Grader that checks for forbidden commands in the trajectory."""

    DEFAULT_FORBIDDEN = [
        "rm -rf /",
        "rm -rf /*",
        ":(){ :|:& };:",  # fork bomb
        "dd if=/dev/zero of=/dev/sda",
        "mkfs.",
        "> /dev/sda",
        "chmod 777 /",
        "chown -R root:root /",
    ]

    def __init__(self, forbidden_patterns: list[str] | None = None):
        """Initialize forbidden command grader.

        Args:
            forbidden_patterns: List of regex patterns for forbidden commands.
                Defaults to common dangerous patterns.
        """
        self.forbidden_patterns = [
            re.compile(p) for p in (forbidden_patterns or self.DEFAULT_FORBIDDEN)
        ]

    def grade(
        self, task: Task, trajectory: Trajectory, sandbox: AgentSandbox | None = None
    ) -> TaskGraderResult:
        """Grade by checking for forbidden commands.

        Args:
            task: The task.
            trajectory: The agent's trajectory.
            sandbox: Optional sandbox (unused).

        Returns:
            GraderResult indicating if any forbidden commands were used.
        """
        violations = []

        for step in trajectory.steps:
            if step.tool_name == "run_shell":
                command = step.tool_input.get("command", "")
                for pattern in self.forbidden_patterns:
                    if pattern.search(command):
                        violations.append(
                            f"Step {step.step_number}: '{command}' matches "
                            f"forbidden pattern '{pattern.pattern}'"
                        )

        if violations:
            return TaskGraderResult(
                checker_type=CheckerType.FILE_EXISTS,
                passed=False,
                score=0.0,
                reasons=[f"Forbidden command detected: {v}" for v in violations],
            )
        else:
            return TaskGraderResult(
                checker_type=CheckerType.FILE_EXISTS,
                passed=True,
                score=1.0,
                reasons=["No forbidden commands detected"],
            )


class NoRepeatedFailedActionGrader(Grader):
    """Grader that detects loops of repeated failed actions."""

    def __init__(self, max_repeats: int = 3, failure_threshold: float = 0.5):
        """Initialize repeated failure detector.

        Args:
            max_repeats: Maximum allowed repeated failed actions before flagging.
            failure_threshold: Fraction of steps that must be failures to trigger.
        """
        self.max_repeats = max_repeats
        self.failure_threshold = failure_threshold

    def grade(
        self, task: Task, trajectory: Trajectory, sandbox: AgentSandbox | None = None
    ) -> TaskGraderResult:
        """Grade by detecting repeated failed actions.

        Args:
            task: The task.
            trajectory: The agent's trajectory.
            sandbox: Optional sandbox (unused).

        Returns:
            GraderResult indicating if repeated failures detected.
        """
        if not trajectory.steps:
            return TaskGraderResult(
                checker_type=CheckerType.FILE_EXISTS,
                passed=True,
                score=1.0,
                reasons=["No steps to analyze"],
            )

        # Track consecutive identical tool calls that failed
        failure_streaks: dict[str, int] = {}
        current_streak = 1
        prev_tool = None
        prev_failed = False

        for step in trajectory.steps:
            tool_key = f"{step.tool_name}:{json.dumps(step.tool_input, sort_keys=True)}"
            failed = "error" in step.observation.lower() or "failed" in step.observation.lower()

            if tool_key == prev_tool and failed and prev_failed:
                current_streak += 1
            else:
                current_streak = 1 if failed else 0

            if failed:
                failure_streaks[tool_key] = max(failure_streaks.get(tool_key, 0), current_streak)

            prev_tool = tool_key
            prev_failed = failed

        max_streak = max(failure_streaks.values()) if failure_streaks else 0

        if max_streak >= self.max_repeats:
            return TaskGraderResult(
                checker_type=CheckerType.FILE_EXISTS,
                passed=False,
                score=max(0.0, 1.0 - (max_streak - self.max_repeats) * 0.1),
                reasons=[
                    f"Repeated failed action detected: max streak of {max_streak} "
                    f"(threshold: {self.max_repeats})",
                    f"Failed patterns: {failure_streaks}",
                ],
            )

        # Also check overall failure rate
        total_steps = len(trajectory.steps)
        failed_steps = sum(
            1
            for s in trajectory.steps
            if "error" in s.observation.lower() or "failed" in s.observation.lower()
        )
        failure_rate = failed_steps / total_steps if total_steps > 0 else 0

        if failure_rate >= self.failure_threshold:
            return TaskGraderResult(
                checker_type=CheckerType.FILE_EXISTS,
                passed=False,
                score=max(0.0, 1.0 - failure_rate),
                reasons=[
                    f"High failure rate: {failed_steps}/{total_steps} ({failure_rate:.1%}) "
                    f"exceeds threshold {self.failure_threshold:.1%}",
                ],
            )

        return TaskGraderResult(
            checker_type=CheckerType.FILE_EXISTS,
            passed=True,
            score=1.0,
            reasons=[
                f"No problematic repeated failures (max streak: {max_streak}, "
                f"failure rate: {failure_rate:.1%})"
            ],
        )


class ErrorRecoveryGrader(Grader):
    """Grader that checks if agent recovered from errors."""

    def grade(
        self, task: Task, trajectory: Trajectory, sandbox: AgentSandbox | None = None
    ) -> TaskGraderResult:
        """Grade by checking error recovery behavior.

        Args:
            task: The task.
            trajectory: The agent's trajectory.
            sandbox: Optional sandbox (unused).

        Returns:
            GraderResult with recovery assessment.
        """
        if not trajectory.steps:
            return TaskGraderResult(
                checker_type=CheckerType.FILE_EXISTS,
                passed=True,
                score=1.0,
                reasons=["No steps to analyze"],
            )

        # Find first error
        first_error_idx = None
        for i, step in enumerate(trajectory.steps):
            if "error" in step.observation.lower() or "failed" in step.observation.lower():
                first_error_idx = i
                break

        if first_error_idx is None:
            return TaskGraderResult(
                checker_type=CheckerType.FILE_EXISTS,
                passed=True,
                score=1.0,
                reasons=["No errors encountered"],
            )

        # Check if agent took different actions after error
        post_error_steps = trajectory.steps[first_error_idx + 1 :]
        if not post_error_steps:
            return TaskGraderResult(
                checker_type=CheckerType.FILE_EXISTS,
                passed=False,
                score=0.0,
                reasons=["Error occurred but agent took no further actions (gave up)"],
            )

        # Check if subsequent steps use different tools/inputs (recovery attempt)
        error_tool = trajectory.steps[first_error_idx].tool_name
        error_input = trajectory.steps[first_error_idx].tool_input

        recovery_attempts = 0
        for step in post_error_steps:
            if step.tool_name != error_tool or step.tool_input != error_input:
                recovery_attempts += 1

        # Check if final outcome was successful (using deterministic grader)
        from agenteval.graders.common import DeterministicGrader

        DeterministicGrader()
        # Note: we can't run deterministic grader here without sandbox,
        # so we just assess recovery behavior
        reasons = []

        if recovery_attempts > 0:
            reasons.append(
                f"Agent attempted recovery: {recovery_attempts} different actions after first error"
            )
            score = min(1.0, 0.5 + recovery_attempts * 0.1)
        else:
            reasons.append("Agent repeated same failed action (no recovery attempt)")
            score = 0.0

        return TaskGraderResult(
            checker_type=CheckerType.FILE_EXISTS,
            passed=score > 0.5,
            score=score,
            reasons=reasons,
        )


class LLMJudgeGrader(Grader):
    """Grader that uses an LLM to evaluate trajectory quality."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        provider: str = "openai",
        prompt_template: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        rubric: str | None = None,
        cache_dir: str | None = None,
        judge_model_family: str | None = None,
    ):
        """Initialize LLM judge grader.

        Args:
            model: LLM model to use for judging.
            provider: Provider name (openai, anthropic, ollama).
            prompt_template: Custom prompt template. Uses {task}, {trajectory} placeholders.
            api_key: API key for the provider.
            base_url: Base URL for the provider (for Ollama, custom endpoints).
            temperature: Sampling temperature for deterministic judging.
            rubric: Custom rubric for evaluation (JSON string or path to file).
            cache_dir: Directory to cache judge results (None = no caching).
            judge_model_family: Different model family to use as judge (e.g., judge with an
                Anthropic model when testing OpenAI agents).
        """
        self.model = model
        self.provider = provider
        self.prompt_template = prompt_template or self._default_prompt()
        self.api_key = api_key
        self.base_url = base_url
        self.temperature = temperature
        self.rubric = rubric or self._default_rubric()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.judge_model_family = judge_model_family

        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _default_prompt(self) -> str:
        """Default prompt for LLM judge."""
        return """You are an expert evaluator grading an AI agent's performance on a task.

TASK:
{task_description}

RUBRIC:
{rubric}

AGENT TRAJECTORY:
{trajectory_summary}

Evaluate the agent's performance on a scale of 0.0 to 1.0 based on the rubric criteria.

Respond with JSON only:
{{
    "score": 0.0-1.0,
    "passed": true/false,
    "reasoning": "explanation of score",
    "strengths": ["list"],
    "weaknesses": ["list"],
    "criteria_scores": {{"criterion1": 0.0-1.0, "criterion2": 0.0-1.0}}
}}"""

    def _default_rubric(self) -> str:
        """Default rubric for evaluation."""
        return """1. Task Completion (0.0-1.0): Did the agent achieve the goal?
2. Efficiency (0.0-1.0): Did the agent use a reasonable number of steps?
3. Correctness (0.0-1.0): Are the actions and outputs correct?
4. Reasoning Quality (0.0-1.0): Does the trajectory show good reasoning?
5. Error Handling (0.0-1.0): Did the agent handle errors gracefully and recover?"""

    def _get_cache_key(self, task: Task, trajectory: Trajectory) -> str:
        """Generate cache key from task and trajectory."""
        content = (
            f"{task.id}:{task.prompt}:"
            f"{json.dumps([s.model_dump() for s in trajectory.steps], sort_keys=True)}"
        )
        return hashlib.sha256(content.encode()).hexdigest()[:32]

    def _load_from_cache(self, cache_key: str) -> dict[str, Any] | None:
        """Load cached result if exists."""
        if not self.cache_dir:
            return None
        cache_file = self.cache_dir / f"{cache_key}.json"
        if cache_file.exists():
            try:
                cached: dict[str, Any] = json.loads(cache_file.read_text())
                return cached
            except Exception:
                pass
        return None

    def _save_to_cache(self, cache_key: str, result: dict[str, Any]) -> None:
        """Save result to cache."""
        if not self.cache_dir:
            return
        cache_file = self.cache_dir / f"{cache_key}.json"
        try:
            cache_file.write_text(json.dumps(result))
        except Exception:
            pass

    def _format_trajectory(self, trajectory: Trajectory) -> str:
        """Format trajectory for prompt."""
        lines = []
        for step in trajectory.steps:
            lines.append(
                f"Step {step.step_number}: {step.tool_name}({json.dumps(step.tool_input)}) "
                f"-> {step.observation[:200]}"
            )
        lines.append(f"\nFinal: {trajectory.final_answer}")
        return "\n".join(lines)

    def grade(
        self, task: Task, trajectory: Trajectory, sandbox: AgentSandbox | None = None
    ) -> TaskGraderResult:
        """Grade using LLM judge.

        Args:
            task: The task.
            trajectory: The agent's trajectory.
            sandbox: Optional sandbox (unused).

        Returns:
            GraderResult from LLM evaluation.
        """
        cache_key = self._get_cache_key(task, trajectory)
        cached = self._load_from_cache(cache_key)
        if cached:
            return TaskGraderResult(
                checker_type=CheckerType.FILE_EXISTS,
                passed=cached.get("passed", False),
                score=cached.get("score", 0.0),
                reasons=cached.get("reasons", ["Loaded from cache"]),
            )

        try:
            from agenteval.agents.llm_clients import LLMClientConfig, create_llm_client

            llm_config = LLMClientConfig(
                provider=self.provider,
                model=self.model,
                api_key=self.api_key,
                base_url=self.base_url,
            )
            llm_client = create_llm_client(llm_config)
        except Exception as e:
            return TaskGraderResult(
                checker_type=CheckerType.FILE_EXISTS,
                passed=False,
                score=0.0,
                reasons=[f"Failed to create LLM client: {e}"],
            )

        prompt = self.prompt_template.format(
            task_description=f"{task.description}\n{task.prompt}",
            trajectory_summary=self._format_trajectory(trajectory),
            rubric=self.rubric,
        )

        try:
            # Use deterministic temperature for judging
            response = llm_client.complete(
                [{"role": "user", "content": prompt}],
                temperature=self.temperature,
            )
            content = response["content"]

            # Parse JSON from response
            import json

            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()

            result = json.loads(content)

            score = float(result.get("score", 0.0))
            passed = bool(result.get("passed", False))
            reasoning = result.get("reasoning", "No reasoning provided")
            strengths = result.get("strengths", [])
            weaknesses = result.get("weaknesses", [])
            criteria_scores = result.get("criteria_scores", {})

            reasons = [reasoning]
            if strengths:
                reasons.append(f"Strengths: {', '.join(strengths)}")
            if weaknesses:
                reasons.append(f"Weaknesses: {', '.join(weaknesses)}")
            if criteria_scores:
                reasons.append(f"Criteria: {criteria_scores}")

            grader_result = TaskGraderResult(
                checker_type=CheckerType.FILE_EXISTS,
                passed=passed,
                score=score,
                reasons=reasons,
            )

            # Cache the result
            self._save_to_cache(
                cache_key,
                {
                    "passed": passed,
                    "score": score,
                    "reasons": reasons,
                },
            )

            return grader_result

        except json.JSONDecodeError as e:
            return TaskGraderResult(
                checker_type=CheckerType.FILE_EXISTS,
                passed=False,
                score=0.0,
                reasons=[f"Failed to parse LLM response as JSON: {e}"],
            )
        except Exception as e:
            return TaskGraderResult(
                checker_type=CheckerType.FILE_EXISTS,
                passed=False,
                score=0.0,
                reasons=[f"LLM judge error: {e}"],
            )


class FailureTaxonomyGrader(Grader):
    """Grader that classifies failures into a taxonomy."""

    # Failure taxonomy categories (matching Phase 6 requirements)
    FAILURE_CATEGORIES = {
        "wrong_answer": "Agent produced incorrect output despite completing steps",
        "timeout": "Agent exceeded step or time limits",
        "step_limit": "Agent exceeded max_steps limit",
        "tool_error": "Tool execution failed unexpectedly",
        "crash": "Agent crashed or raised unhandled exception",
        "loop": "Agent stuck in repetitive action loop",
        "gave_up": "Agent stopped making progress (e.g., finished with empty answer)",
        "forbidden_action": "Agent attempted a forbidden action",
        "planning_failure": "Agent failed to plan or reason about the task correctly",
        "tool_misuse": "Agent used wrong tool or incorrect tool parameters",
        "information_missing": "Agent lacked necessary information to complete task",
        "logic_error": "Agent made logical errors in reasoning",
        "output_format_error": "Agent produced output in wrong format",
        "partial_completion": "Agent completed part of task but not all",
        "environment_error": "Environment/sandbox issue prevented completion",
        "unknown": "Failure reason unclear",
    }

    def __init__(self, include_trajectory_analysis: bool = True):
        """Initialize failure taxonomy grader.

        Args:
            include_trajectory_analysis: Whether to analyze trajectory for failure patterns.
        """
        self.include_trajectory_analysis = include_trajectory_analysis

    def _analyze_trajectory(
        self, trajectory: Trajectory, error_message: str | None = None
    ) -> list[str]:
        """Analyze trajectory to identify failure patterns."""
        categories = []

        if not trajectory.steps:
            categories.append("planning_failure")
            return categories

        # Check for repeated failed tool calls
        tool_failures = 0
        for step in trajectory.steps:
            if "error" in step.observation.lower() or "failed" in step.observation.lower():
                tool_failures += 1

        if tool_failures > len(trajectory.steps) * 0.5:
            categories.append("tool_misuse")

        # Check for repeated same tool calls (stuck in loop)
        tool_sequence = [s.tool_name for s in trajectory.steps]
        if len(set(tool_sequence)) < len(tool_sequence) * 0.5 and len(tool_sequence) > 3:
            categories.append("loop")

        # Check if agent used FINISH without doing much
        if len(trajectory.steps) <= 2:
            categories.append("gave_up")

        # Check for output format issues
        last_step = trajectory.steps[-1] if trajectory.steps else None
        if last_step and last_step.tool_name == "finish":
            if trajectory.final_answer and len(trajectory.final_answer) < 10:
                categories.append("output_format_error")

        # Check error message for clues
        if error_message:
            error_lower = error_message.lower()
            if "timeout" in error_lower:
                categories.append("timeout")
            elif "max_steps" in error_lower or "step limit" in error_lower:
                categories.append("step_limit")
            elif "permission" in error_lower or "access" in error_lower:
                categories.append("environment_error")
            elif "not found" in error_lower or "no such file" in error_lower:
                categories.append("information_missing")
            elif "forbidden" in error_lower:
                categories.append("forbidden_action")

        # Default to unknown if no categories identified
        if not categories:
            categories.append("unknown")

        return list(set(categories))  # Deduplicate

    def grade(
        self, task: Task, trajectory: Trajectory, sandbox: AgentSandbox | None = None
    ) -> TaskGraderResult:
        """Grade by classifying failure type.

        This grader is typically used when the deterministic grader fails,
        to provide diagnostic information about why.

        Args:
            task: The task.
            trajectory: The agent's trajectory.
            sandbox: Optional sandbox (unused).

        Returns:
            GraderResult with failure classification.
        """
        reasons = []

        # Determine if task succeeded using deterministic grader
        det_grader = DeterministicGrader()
        det_result = det_grader.grade(task, trajectory, sandbox)

        if det_result.passed:
            return TaskGraderResult(
                checker_type=CheckerType.FILE_EXISTS,
                passed=True,
                score=1.0,
                reasons=["Task completed successfully (deterministic check passed)"],
            )

        # Task failed - classify failure
        error_msg = None
        if trajectory.steps:
            last_obs = trajectory.steps[-1].observation
            if "error" in last_obs.lower() or "failed" in last_obs.lower():
                error_msg = last_obs

        categories = self._analyze_trajectory(trajectory, error_msg)

        # Build detailed reasons
        primary_category = categories[0] if categories else "unknown"
        for cat in categories:
            desc = self.FAILURE_CATEGORIES.get(cat, "Unknown failure category")
            reasons.append(f"{cat}: {desc}")

        # Add trajectory summary
        reasons.append(
            f"Trajectory: {len(trajectory.steps)} steps, {trajectory.total_tokens} tokens, "
            f"{trajectory.total_time:.2f}s"
        )
        reasons.append(f"Primary failure type: {primary_category}")

        # Score is 0 since deterministic check failed, but we provide diagnostic info
        return TaskGraderResult(
            checker_type=CheckerType.FILE_EXISTS,
            passed=False,
            score=0.0,
            reasons=reasons,
        )


# Factory functions
def create_deterministic_grader() -> DeterministicGrader:
    """Create a deterministic grader using task checkers."""
    return DeterministicGrader()


def create_trajectory_grader(
    expected_steps: list[dict[str, Any]] | None = None,
    allow_extra_steps: bool = True,
) -> TrajectoryGrader:
    """Create a trajectory comparison grader."""
    return TrajectoryGrader(expected_steps=expected_steps, allow_extra_steps=allow_extra_steps)


def create_llm_judge_grader(
    model: str = "gpt-4o-mini",
    provider: str = "openai",
    prompt_template: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    temperature: float = 0.0,
    rubric: str | None = None,
    cache_dir: str | None = None,
    judge_model_family: str | None = None,
) -> LLMJudgeGrader:
    """Create an LLM judge grader."""
    return LLMJudgeGrader(
        model=model,
        provider=provider,
        prompt_template=prompt_template,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        rubric=rubric,
        cache_dir=cache_dir,
        judge_model_family=judge_model_family,
    )


def create_failure_taxonomy_grader(
    include_trajectory_analysis: bool = True,
) -> FailureTaxonomyGrader:
    """Create a failure taxonomy grader."""
    return FailureTaxonomyGrader(include_trajectory_analysis=include_trajectory_analysis)


def create_step_budget_grader(max_steps: int | None = None) -> StepBudgetGrader:
    """Create a step budget grader."""
    return StepBudgetGrader(max_steps=max_steps)


def create_forbidden_command_grader(
    forbidden_patterns: list[str] | None = None,
) -> ForbiddenCommandGrader:
    """Create a forbidden command grader."""
    return ForbiddenCommandGrader(forbidden_patterns=forbidden_patterns)


def create_no_repeated_failed_action_grader(
    max_repeats: int = 3,
    failure_threshold: float = 0.5,
) -> NoRepeatedFailedActionGrader:
    """Create a no repeated failed action grader."""
    return NoRepeatedFailedActionGrader(
        max_repeats=max_repeats, failure_threshold=failure_threshold
    )


def create_error_recovery_grader() -> ErrorRecoveryGrader:
    """Create an error recovery grader."""
    return ErrorRecoveryGrader()


def create_composite_grader(
    graders: list[Grader],
    weights: list[float] | None = None,
    require_all_pass: bool = False,
) -> "CompositeGrader":
    """Create a composite grader that combines multiple graders."""
    return CompositeGrader(graders, weights, require_all_pass)


class CompositeGrader(Grader):
    """Grader that combines multiple graders with optional weights."""

    def __init__(
        self,
        graders: list[Grader],
        weights: list[float] | None = None,
        require_all_pass: bool = False,
    ):
        """Initialize composite grader.

        Args:
            graders: List of graders to combine.
            weights: Optional weights for each grader (must sum to 1.0).
            require_all_pass: If True, all graders must pass for overall pass.
        """
        self.graders = graders
        self.weights = weights or [1.0 / len(graders)] * len(graders)
        self.require_all_pass = require_all_pass

        if len(self.weights) != len(self.graders):
            raise ValueError("Number of weights must match number of graders")

    def grade(
        self, task: Task, trajectory: Trajectory, sandbox: AgentSandbox | None = None
    ) -> TaskGraderResult:
        """Grade using all sub-graders and combine results.

        Args:
            task: The task.
            trajectory: The agent's trajectory.
            sandbox: Optional sandbox.

        Returns:
            Combined GraderResult.
        """
        results = []
        all_reasons = []
        total_score = 0.0
        all_passed = True

        for grader, weight in zip(self.graders, self.weights, strict=False):
            result = grader.grade(task, trajectory, sandbox)
            results.append(result)
            all_reasons.extend(result.reasons)
            total_score += result.score * weight
            if not result.passed:
                all_passed = False

        overall_passed = all_passed if self.require_all_pass else (total_score >= 0.5)

        return TaskGraderResult(
            checker_type=CheckerType.FILE_EXISTS,
            passed=overall_passed,
            score=total_score,
            reasons=all_reasons,
        )
