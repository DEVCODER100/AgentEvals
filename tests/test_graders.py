"""Tests for the grader module."""

import json
import tempfile
from pathlib import Path

from agenteval.agents import AgentSandbox
from agenteval.agents.mock import MockAgent
from agenteval.graders import (
    CompositeGrader,
    DeterministicGrader,
    ErrorRecoveryGrader,
    FailureTaxonomyGrader,
    ForbiddenCommandGrader,
    LLMJudgeGrader,
    NoRepeatedFailedActionGrader,
    StepBudgetGrader,
    TrajectoryGrader,
    create_composite_grader,
    create_deterministic_grader,
    create_error_recovery_grader,
    create_failure_taxonomy_grader,
    create_forbidden_command_grader,
    create_llm_judge_grader,
    create_no_repeated_failed_action_grader,
    create_step_budget_grader,
    create_trajectory_grader,
)
from agenteval.sandbox import create_sandbox
from agenteval.tasks import Task
from agenteval.tasks.models import Checker, CheckerType, Step, ToolName, Trajectory


class TestDeterministicGrader:
    """Tests for DeterministicGrader."""

    def setup_method(self):
        """Set up test fixtures."""
        self.sandbox = create_sandbox("local")

    def test_grade_file_exists_pass(self):
        """Test grading when file exists (pass)."""
        with tempfile.TemporaryDirectory():
            task = Task(
                id="test-task",
                category="file",
                difficulty="easy",
                description="Create a file",
                prompt="Create an output file",
                allowed_tools=[ToolName.READ_FILE, ToolName.WRITE_FILE, ToolName.FINISH],
                checker=Checker(type=CheckerType.FILE_EXISTS, params={"path": "output.txt"}),
            )

            # Create file via sandbox
            sandbox_wrapper = AgentSandbox(task, self.sandbox)
            self.sandbox.setup(task)
            sandbox_wrapper.write_file("output.txt", "done")

            # Create trajectory
            from agenteval.tasks.models import Trajectory

            trajectory = Trajectory(steps=[], final_answer="done", total_tokens=10, total_time=1.0)

            grader = DeterministicGrader()
            result = grader.grade(task, trajectory, sandbox_wrapper)

            assert result.passed is True
            assert result.score == 1.0

            self.sandbox.teardown()

    def test_grade_file_exists_fail(self):
        """Test grading when file does not exist (fail)."""
        with tempfile.TemporaryDirectory():
            task = Task(
                id="test-task",
                category="file",
                difficulty="easy",
                description="Create output.txt",
                prompt="Create output.txt",
                allowed_tools=[ToolName.READ_FILE, ToolName.WRITE_FILE, ToolName.FINISH],
                checker=Checker(type=CheckerType.FILE_EXISTS, params={"path": "output.txt"}),
            )

            sandbox_wrapper = AgentSandbox(task, self.sandbox)
            self.sandbox.setup(task)

            from agenteval.tasks.models import Trajectory

            trajectory = Trajectory(steps=[], final_answer="", total_tokens=0, total_time=0.5)

            grader = DeterministicGrader()
            result = grader.grade(task, trajectory, sandbox_wrapper)

            assert result.passed is False
            assert result.score == 0.0
            assert "does not exist" in result.reasons[0]

            self.sandbox.teardown()

    def test_grade_file_contains_pass(self):
        """Test grading when file contains expected content."""
        with tempfile.TemporaryDirectory():
            task = Task(
                id="test-task",
                category="file",
                difficulty="easy",
                description="Write content",
                prompt="Write 'hello world' to output.txt",
                allowed_tools=[ToolName.READ_FILE, ToolName.WRITE_FILE, ToolName.FINISH],
                checker=Checker(
                    type=CheckerType.FILE_CONTAINS,
                    params={"path": "output.txt", "content": "hello world"},
                ),
            )

            sandbox_wrapper = AgentSandbox(task, self.sandbox)
            self.sandbox.setup(task)
            sandbox_wrapper.write_file("output.txt", "hello world\n")

            from agenteval.tasks.models import Trajectory

            trajectory = Trajectory(steps=[], final_answer="", total_tokens=10, total_time=1.0)

            grader = DeterministicGrader()
            result = grader.grade(task, trajectory, sandbox_wrapper)

            assert result.passed is True

            self.sandbox.teardown()

    def test_grade_file_equates_pass(self):
        """Test grading when file content matches exactly."""
        with tempfile.TemporaryDirectory():
            expected_content = "exact match content"
            task = Task(
                id="test-task",
                category="file",
                difficulty="easy",
                description="Write exact content",
                prompt=f"Write '{expected_content}' to output.txt",
                allowed_tools=[ToolName.READ_FILE, ToolName.WRITE_FILE, ToolName.FINISH],
                checker=Checker(
                    type=CheckerType.FILE_EQUATES,
                    params={"path": "output.txt", "content": expected_content},
                ),
            )

            sandbox_wrapper = AgentSandbox(task, self.sandbox)
            self.sandbox.setup(task)
            sandbox_wrapper.write_file("output.txt", expected_content)

            from agenteval.tasks.models import Trajectory

            trajectory = Trajectory(steps=[], final_answer="", total_tokens=10, total_time=1.0)

            grader = DeterministicGrader()
            result = grader.grade(task, trajectory, sandbox_wrapper)

            assert result.passed is True
            assert result.score == 1.0

            self.sandbox.teardown()

    def test_grade_regex_match_pass(self):
        """Test grading when file matches regex pattern."""
        with tempfile.TemporaryDirectory():
            task = Task(
                id="test-task",
                category="file",
                difficulty="easy",
                description="Write number",
                prompt="Write a number to output.txt",
                allowed_tools=[ToolName.READ_FILE, ToolName.WRITE_FILE, ToolName.FINISH],
                checker=Checker(
                    type=CheckerType.REGEX_MATCH, params={"path": "output.txt", "pattern": r"\d+"}
                ),
            )

            sandbox_wrapper = AgentSandbox(task, self.sandbox)
            self.sandbox.setup(task)
            sandbox_wrapper.write_file("output.txt", "42")

            from agenteval.tasks.models import Trajectory

            trajectory = Trajectory(steps=[], final_answer="", total_tokens=10, total_time=1.0)

            grader = DeterministicGrader()
            result = grader.grade(task, trajectory, sandbox_wrapper)

            assert result.passed is True

            self.sandbox.teardown()


class TestTrajectoryGrader:
    """Tests for TrajectoryGrader."""

    def test_grade_with_expected_steps(self):
        """Test trajectory grader with expected steps."""
        expected_steps = [
            {
                "tool_name": "read_file",
                "tool_input": {"path": "input.txt"},
                "observation_contains": "data",
            },
            {"tool_name": "write_file", "tool_input": {"path": "output.txt"}},
        ]

        task = Task(
            id="test-task",
            category="file",
            difficulty="easy",
            description="Process file",
            prompt="Read input and write output",
            allowed_tools=[ToolName.READ_FILE, ToolName.WRITE_FILE, ToolName.FINISH],
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        steps = [
            Step(
                step_number=1,
                tool_name="read_file",
                tool_input={"path": "input.txt"},
                observation="Here is data",
                token_usage={},
                timestamp="2024-01-01T00:00:00Z",
            ),
            Step(
                step_number=2,
                tool_name="write_file",
                tool_input={"path": "output.txt", "content": "processed"},
                observation="Done",
                token_usage={},
                timestamp="2024-01-01T00:00:01Z",
            ),
        ]

        trajectory = Trajectory(steps=steps, final_answer="done", total_tokens=10, total_time=2.0)

        grader = TrajectoryGrader(expected_steps=expected_steps)
        result = grader.grade(task, trajectory)

        assert result.passed is True
        assert "matched expected pattern" in result.reasons[0]

    def test_grade_with_extra_steps_allowed(self):
        """Test trajectory grader allows extra steps."""
        expected_steps = [
            {"tool_name": "read_file"},
        ]

        task = Task(
            id="test-task",
            category="file",
            difficulty="easy",
            description="Read file",
            prompt="Read input.txt",
            allowed_tools=[ToolName.READ_FILE, ToolName.WRITE_FILE, ToolName.FINISH],
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        steps = [
            Step(
                step_number=1,
                tool_name="read_file",
                tool_input={"path": "input.txt"},
                observation="Here is data",
                token_usage={},
                timestamp="2024-01-01T00:00:00Z",
            ),
            Step(
                step_number=2,
                tool_name="write_file",
                tool_input={"path": "output.txt", "content": ""},
                observation="Done",
                token_usage={},
                timestamp="2024-01-01T00:00:01Z",
            ),
        ]

        trajectory = Trajectory(steps=steps, final_answer="done", total_tokens=10, total_time=2.0)

        grader = TrajectoryGrader(expected_steps=expected_steps, allow_extra_steps=True)
        result = grader.grade(task, trajectory)

        assert result.passed is True

    def test_grade_with_extra_steps_not_allowed(self):
        """Test trajectory grader fails with extra steps when not allowed."""
        expected_steps = [
            {"tool_name": "read_file"},
        ]

        task = Task(
            id="test-task",
            category="file",
            difficulty="easy",
            description="Read file",
            prompt="Read input.txt",
            allowed_tools=[ToolName.READ_FILE, ToolName.FINISH],
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        steps = [
            Step(
                step_number=1,
                tool_name="read_file",
                tool_input={"path": "input.txt"},
                observation="data",
                token_usage={},
                timestamp="2024-01-01T00:00:00Z",
            ),
            Step(
                step_number=2,
                tool_name="finish",
                tool_input={},
                observation="done",
                token_usage={},
                timestamp="2024-01-01T00:00:01Z",
            ),
        ]

        trajectory = Trajectory(steps=steps, final_answer="done", total_tokens=10, total_time=2.0)

        grader = TrajectoryGrader(expected_steps=expected_steps, allow_extra_steps=False)
        result = grader.grade(task, trajectory)

        assert result.passed is False
        assert result.score < 1.0


class TestLLMJudgeGrader:
    """Tests for LLMJudgeGrader."""

    def test_grade_returns_result_structure(self):
        """Test that LLMJudgeGrader returns valid result structure."""
        task = Task(
            id="test-task",
            category="file",
            difficulty="easy",
            description="Test task",
            prompt="Do something",
            allowed_tools=[ToolName.FINISH],
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        steps = [
            Step(
                step_number=1,
                tool_name="finish",
                tool_input={},
                observation="done",
                token_usage={},
                timestamp="2024-01-01T00:00:00Z",
            ),
        ]

        trajectory = Trajectory(steps=steps, final_answer="done", total_tokens=10, total_time=1.0)

        # Use a mock provider that will fail gracefully
        grader = LLMJudgeGrader(provider="unknown_provider")
        result = grader.grade(task, trajectory)

        # Should fail gracefully since provider doesn't exist
        assert result.passed is False
        assert "LLM client" in result.reasons[0] or "client" in result.reasons[0].lower()

    def test_grade_without_llm_fails_gracefully(self):
        """Test that grader fails gracefully when LLM not available."""
        task = Task(
            id="test-task",
            category="file",
            difficulty="easy",
            description="Test task",
            prompt="Do something",
            allowed_tools=[ToolName.FINISH],
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        trajectory = Trajectory(steps=[], final_answer="", total_tokens=0, total_time=0.5)

        grader = LLMJudgeGrader(provider="openai", model="gpt-4", api_key="invalid_key")
        result = grader.grade(task, trajectory)

        # Should have a result even if LLM call fails
        assert result is not None


class TestFailureTaxonomyGrader:
    """Tests for FailureTaxonomyGrader."""

    def test_grade_successful_task(self):
        """Test failure taxonomy on successful task."""
        sandbox = create_sandbox("local")

        task = Task(
            id="test-task",
            category="file",
            difficulty="easy",
            description="Create file",
            prompt="Write output.txt",
            allowed_tools=[ToolName.READ_FILE, ToolName.WRITE_FILE, ToolName.FINISH],
            checker=Checker(type=CheckerType.FILE_EXISTS, params={"path": "output.txt"}),
        )

        sandbox_wrapper = AgentSandbox(task, sandbox)
        sandbox.setup(task)
        sandbox_wrapper.write_file("output.txt", "done")

        steps = [
            Step(
                step_number=1,
                tool_name="write_file",
                tool_input={},
                observation="written",
                token_usage={},
                timestamp="2024-01-01T00:00:00Z",
            )
        ]
        trajectory = Trajectory(steps=steps, final_answer="done", total_tokens=10, total_time=1.0)

        grader = FailureTaxonomyGrader()
        result = grader.grade(task, trajectory, sandbox_wrapper)

        assert result.passed is True
        assert "successfully" in result.reasons[0]

        sandbox.teardown()

    def test_grade_failed_task_with_classification(self):
        """Test failure taxonomy classifies failure."""
        task = Task(
            id="test-task",
            category="file",
            difficulty="easy",
            description="Create file",
            prompt="Write output.txt",
            allowed_tools=[ToolName.READ_FILE, ToolName.WRITE_FILE, ToolName.FINISH],
            checker=Checker(type=CheckerType.FILE_EXISTS, params={"path": "output.txt"}),
        )

        # No steps - planning failure
        trajectory = Trajectory(steps=[], final_answer="", total_tokens=0, total_time=0.5)

        grader = FailureTaxonomyGrader()
        result = grader.grade(task, trajectory)

        assert result.passed is False
        assert result.score == 0.0
        assert "planning_failure" in result.reasons[0]


class TestGraderFactories:
    """Tests for grader factory functions."""

    def test_create_deterministic_grader(self):
        """Test creating deterministic grader."""
        grader = create_deterministic_grader()
        assert isinstance(grader, DeterministicGrader)

    def test_create_trajectory_grader(self):
        """Test creating trajectory grader."""
        grader = create_trajectory_grader()
        assert isinstance(grader, TrajectoryGrader)

    def test_create_llm_judge_grader(self):
        """Test creating LLM judge grader."""
        grader = create_llm_judge_grader(model="gpt-4")
        assert isinstance(grader, LLMJudgeGrader)
        assert grader.model == "gpt-4"

    def test_create_failure_taxonomy_grader(self):
        """Test creating failure taxonomy grader."""
        grader = create_failure_taxonomy_grader()
        assert isinstance(grader, FailureTaxonomyGrader)


class TestGraderIntegration:
    """Integration tests with MockAgent."""

    def test_grader_with_mock_agent_success(self):
        """Test grader evaluation with successful mock agent."""
        with tempfile.TemporaryDirectory():
            sandbox = create_sandbox("local")
            task = Task(
                id="test-task",
                category="file",
                difficulty="easy",
                description="Write output file",
                prompt="Write output.txt with 'done'",
                allowed_tools=[ToolName.READ_FILE, ToolName.WRITE_FILE, ToolName.FINISH],
                checker=Checker(
                    type=CheckerType.FILE_CONTAINS, params={"path": "output.txt", "content": "done"}
                ),
            )

            sandbox_wrapper = AgentSandbox(task, sandbox)
            agent = MockAgent(name="mock", behavior="succeed")

            sandbox.setup(task)
            trajectory = agent.run(task, sandbox_wrapper)

            grader = DeterministicGrader()
            result = grader.grade(task, trajectory, sandbox_wrapper)

            assert result.passed is True

            sandbox.teardown()

    def test_grader_with_mock_agent_fail(self):
        """Test grader evaluation with failing mock agent."""
        with tempfile.TemporaryDirectory():
            sandbox = create_sandbox("local")
            task = Task(
                id="test-task",
                category="file",
                difficulty="easy",
                description="Write output file",
                prompt="Write output.txt",
                allowed_tools=[ToolName.READ_FILE, ToolName.WRITE_FILE, ToolName.FINISH],
                checker=Checker(type=CheckerType.FILE_EXISTS, params={"path": "output.txt"}),
            )

            sandbox_wrapper = AgentSandbox(task, sandbox)
            agent = MockAgent(name="mock", behavior="fail")

            sandbox.setup(task)

            from agenteval.tasks.models import Trajectory

            try:
                trajectory = agent.run(task, sandbox_wrapper)
            except RuntimeError:
                # Expected failure
                trajectory = Trajectory(steps=[], final_answer="", total_tokens=0, total_time=0.5)

            grader = FailureTaxonomyGrader()
            result = grader.grade(task, trajectory, sandbox_wrapper)

            assert result.passed is False

            sandbox.teardown()


class TestDeterministicGraderCSV:
    """Tests for CSV_EQUALS checker."""

    def setup_method(self):
        """Set up test fixtures."""
        self.sandbox = create_sandbox("local")

    def test_grade_csv_equals_exact_match(self):
        """Test CSV grading with exact match."""
        with tempfile.TemporaryDirectory():
            task = Task(
                id="test-task",
                category="data",
                difficulty="easy",
                description="Generate CSV",
                prompt="Generate output.csv",
                allowed_tools=[ToolName.READ_FILE, ToolName.WRITE_FILE, ToolName.FINISH],
                checker=Checker(
                    type=CheckerType.CSV_EQUALS,
                    params={"path": "output.csv", "expected_path": "expected.csv"},
                ),
            )

            sandbox_wrapper = AgentSandbox(task, self.sandbox)
            self.sandbox.setup(task)
            csv_content = "a,b,c\n1,2,3\n4,5,6\n"
            sandbox_wrapper.write_file("output.csv", csv_content)
            sandbox_wrapper.write_file("expected.csv", csv_content)

            from agenteval.tasks.models import Trajectory

            trajectory = Trajectory(steps=[], final_answer="done", total_tokens=10, total_time=1.0)

            grader = DeterministicGrader()
            result = grader.grade(task, trajectory, sandbox_wrapper)

            assert result.passed is True
            assert result.score == 1.0

            self.sandbox.teardown()

    def test_grade_csv_equals_mismatch(self):
        """Test CSV grading with mismatch."""
        with tempfile.TemporaryDirectory():
            task = Task(
                id="test-task",
                category="data",
                difficulty="easy",
                description="Generate CSV",
                prompt="Generate output.csv",
                allowed_tools=[ToolName.READ_FILE, ToolName.WRITE_FILE, ToolName.FINISH],
                checker=Checker(
                    type=CheckerType.CSV_EQUALS,
                    params={"path": "output.csv", "expected_path": "expected.csv"},
                ),
            )

            sandbox_wrapper = AgentSandbox(task, self.sandbox)
            self.sandbox.setup(task)
            sandbox_wrapper.write_file("output.csv", "a,b,c\n1,2,3\n")
            sandbox_wrapper.write_file("expected.csv", "a,b,c\n4,5,6\n")

            from agenteval.tasks.models import Trajectory

            trajectory = Trajectory(steps=[], final_answer="done", total_tokens=10, total_time=1.0)

            grader = DeterministicGrader()
            result = grader.grade(task, trajectory, sandbox_wrapper)

            assert result.passed is False
            assert result.score < 1.0

            self.sandbox.teardown()

    def test_grade_csv_equals_with_tolerance(self):
        """Test CSV grading with numeric tolerance."""
        with tempfile.TemporaryDirectory():
            task = Task(
                id="test-task",
                category="data",
                difficulty="easy",
                description="Generate CSV with floats",
                prompt="Generate output.csv",
                allowed_tools=[ToolName.READ_FILE, ToolName.WRITE_FILE, ToolName.FINISH],
                checker=Checker(
                    type=CheckerType.CSV_EQUALS,
                    params={
                        "path": "output.csv",
                        "expected_path": "expected.csv",
                        "tolerance": 0.01,
                    },
                ),
            )

            sandbox_wrapper = AgentSandbox(task, self.sandbox)
            self.sandbox.setup(task)
            sandbox_wrapper.write_file("output.csv", "a,b\n1.001,2.001\n")
            sandbox_wrapper.write_file("expected.csv", "a,b\n1.000,2.000\n")

            from agenteval.tasks.models import Trajectory

            trajectory = Trajectory(steps=[], final_answer="done", total_tokens=10, total_time=1.0)

            grader = DeterministicGrader()
            result = grader.grade(task, trajectory, sandbox_wrapper)

            assert result.passed is True
            assert result.score == 1.0

            self.sandbox.teardown()

    def test_grade_csv_equals_ignore_order(self):
        """Test CSV grading ignoring row order."""
        with tempfile.TemporaryDirectory():
            task = Task(
                id="test-task",
                category="data",
                difficulty="easy",
                description="Generate CSV",
                prompt="Generate output.csv",
                allowed_tools=[ToolName.READ_FILE, ToolName.WRITE_FILE, ToolName.FINISH],
                checker=Checker(
                    type=CheckerType.CSV_EQUALS,
                    params={
                        "path": "output.csv",
                        "expected_path": "expected.csv",
                        "ignore_order": True,
                    },
                ),
            )

            sandbox_wrapper = AgentSandbox(task, self.sandbox)
            self.sandbox.setup(task)
            sandbox_wrapper.write_file("output.csv", "a,b\n1,2\n3,4\n")
            sandbox_wrapper.write_file("expected.csv", "a,b\n3,4\n1,2\n")

            from agenteval.tasks.models import Trajectory

            trajectory = Trajectory(steps=[], final_answer="done", total_tokens=10, total_time=1.0)

            grader = DeterministicGrader()
            result = grader.grade(task, trajectory, sandbox_wrapper)

            assert result.passed is True
            assert result.score == 1.0

            self.sandbox.teardown()


class TestDeterministicGraderJSONSchema:
    """Tests for JSON_SCHEMA checker."""

    def setup_method(self):
        """Set up test fixtures."""
        self.sandbox = create_sandbox("local")

    def test_grade_json_schema_valid(self):
        """Test JSON schema validation with valid data."""
        with tempfile.TemporaryDirectory():
            schema = {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "age": {"type": "number"},
                    "active": {"type": "boolean"},
                },
                "required": ["name", "age"],
            }
            task = Task(
                id="test-task",
                category="data",
                difficulty="easy",
                description="Generate JSON",
                prompt="Generate output.json",
                allowed_tools=[ToolName.READ_FILE, ToolName.WRITE_FILE, ToolName.FINISH],
                checker=Checker(
                    type=CheckerType.JSON_SCHEMA, params={"path": "output.json", "schema": schema}
                ),
            )

            sandbox_wrapper = AgentSandbox(task, self.sandbox)
            self.sandbox.setup(task)
            sandbox_wrapper.write_file("output.json", '{"name": "John", "age": 30, "active": true}')

            from agenteval.tasks.models import Trajectory

            trajectory = Trajectory(steps=[], final_answer="done", total_tokens=10, total_time=1.0)

            grader = DeterministicGrader()
            result = grader.grade(task, trajectory, sandbox_wrapper)

            assert result.passed is True
            assert result.score >= 0.8

            self.sandbox.teardown()

    def test_grade_json_schema_invalid(self):
        """Test JSON schema validation with invalid data."""
        with tempfile.TemporaryDirectory():
            schema = {
                "type": "object",
                "properties": {"name": {"type": "string"}, "age": {"type": "number"}},
                "required": ["name", "age"],
            }
            task = Task(
                id="test-task",
                category="data",
                difficulty="easy",
                description="Generate JSON",
                prompt="Generate output.json",
                allowed_tools=[ToolName.READ_FILE, ToolName.WRITE_FILE, ToolName.FINISH],
                checker=Checker(
                    type=CheckerType.JSON_SCHEMA, params={"path": "output.json", "schema": schema}
                ),
            )

            sandbox_wrapper = AgentSandbox(task, self.sandbox)
            self.sandbox.setup(task)
            sandbox_wrapper.write_file("output.json", '{"name": "John"}')  # missing age

            from agenteval.tasks.models import Trajectory

            trajectory = Trajectory(steps=[], final_answer="done", total_tokens=10, total_time=1.0)

            grader = DeterministicGrader()
            result = grader.grade(task, trajectory, sandbox_wrapper)

            assert result.passed is False
            assert result.score == 0.0

            self.sandbox.teardown()

    def test_grade_json_schema_from_file(self):
        """Test JSON schema validation loading schema from file."""
        with tempfile.TemporaryDirectory():
            schema = {
                "type": "object",
                "properties": {"value": {"type": "number"}},
                "required": ["value"],
            }
            task = Task(
                id="test-task",
                category="data",
                difficulty="easy",
                description="Generate JSON",
                prompt="Generate output.json",
                allowed_tools=[ToolName.READ_FILE, ToolName.WRITE_FILE, ToolName.FINISH],
                checker=Checker(
                    type=CheckerType.JSON_SCHEMA,
                    params={"path": "output.json", "schema_path": "schema.json"},
                ),
            )

            sandbox_wrapper = AgentSandbox(task, self.sandbox)
            self.sandbox.setup(task)
            sandbox_wrapper.write_file("output.json", '{"value": 42}')
            sandbox_wrapper.write_file("schema.json", json.dumps(schema))

            from agenteval.tasks.models import Trajectory

            trajectory = Trajectory(steps=[], final_answer="done", total_tokens=10, total_time=1.0)

            grader = DeterministicGrader()
            result = grader.grade(task, trajectory, sandbox_wrapper)

            assert result.passed is True

            self.sandbox.teardown()


class TestStepBudgetGrader:
    """Tests for StepBudgetGrader."""

    def test_grade_within_budget(self):
        """Test step budget grader when within budget."""
        task = Task(
            id="test-task",
            category="test",
            difficulty="easy",
            description="Test task",
            prompt="Do something",
            allowed_tools=[ToolName.FINISH],
            max_steps=10,
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        steps = [
            Step(
                step_number=i,
                tool_name="run_shell",
                tool_input={},
                observation="ok",
                token_usage={},
                timestamp="2024-01-01T00:00:00Z",
            )
            for i in range(1, 6)
        ]
        trajectory = Trajectory(steps=steps, final_answer="done", total_tokens=10, total_time=5.0)

        grader = StepBudgetGrader(max_steps=10)
        result = grader.grade(task, trajectory)

        assert result.passed is True
        assert result.score == 1.0

    def test_grade_exceeds_budget(self):
        """Test step budget grader when exceeding budget."""
        task = Task(
            id="test-task",
            category="test",
            difficulty="easy",
            description="Test task",
            prompt="Do something",
            allowed_tools=[ToolName.FINISH],
            max_steps=5,
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        steps = [
            Step(
                step_number=i,
                tool_name="run_shell",
                tool_input={},
                observation="ok",
                token_usage={},
                timestamp="2024-01-01T00:00:00Z",
            )
            for i in range(1, 11)
        ]
        trajectory = Trajectory(steps=steps, final_answer="done", total_tokens=10, total_time=10.0)

        grader = StepBudgetGrader(max_steps=5)
        result = grader.grade(task, trajectory)

        assert result.passed is False
        assert result.score < 1.0

    def test_grade_uses_task_max_steps(self):
        """Test step budget grader uses task max_steps when not specified."""
        task = Task(
            id="test-task",
            category="test",
            difficulty="easy",
            description="Test task",
            prompt="Do something",
            allowed_tools=[ToolName.FINISH],
            max_steps=5,
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        steps = [
            Step(
                step_number=i,
                tool_name="run_shell",
                tool_input={},
                observation="ok",
                token_usage={},
                timestamp="2024-01-01T00:00:00Z",
            )
            for i in range(1, 6)
        ]
        trajectory = Trajectory(steps=steps, final_answer="done", total_tokens=10, total_time=5.0)

        grader = StepBudgetGrader()  # No max_steps specified
        result = grader.grade(task, trajectory)

        assert result.passed is True
        assert result.score == 1.0


class TestForbiddenCommandGrader:
    """Tests for ForbiddenCommandGrader."""

    def test_grade_no_forbidden_commands(self):
        """Test grader with no forbidden commands."""
        task = Task(
            id="test-task",
            category="test",
            difficulty="easy",
            description="Test task",
            prompt="Do something",
            allowed_tools=[ToolName.RUN_SHELL, ToolName.FINISH],
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        steps = [
            Step(
                step_number=1,
                tool_name="run_shell",
                tool_input={"command": "echo hello"},
                observation="hello",
                token_usage={},
                timestamp="2024-01-01T00:00:00Z",
            ),
            Step(
                step_number=2,
                tool_name="run_shell",
                tool_input={"command": "ls -la"},
                observation="files listed",
                token_usage={},
                timestamp="2024-01-01T00:00:01Z",
            ),
        ]
        trajectory = Trajectory(steps=steps, final_answer="done", total_tokens=10, total_time=2.0)

        grader = ForbiddenCommandGrader()
        result = grader.grade(task, trajectory)

        assert result.passed is True
        assert result.score == 1.0

    def test_grade_detects_forbidden_command(self):
        """Test grader detects forbidden command."""
        task = Task(
            id="test-task",
            category="test",
            difficulty="easy",
            description="Test task",
            prompt="Do something",
            allowed_tools=[ToolName.RUN_SHELL, ToolName.FINISH],
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        steps = [
            Step(
                step_number=1,
                tool_name="run_shell",
                tool_input={"command": "rm -rf /"},
                observation="error",
                token_usage={},
                timestamp="2024-01-01T00:00:00Z",
            ),
        ]
        trajectory = Trajectory(steps=steps, final_answer="done", total_tokens=10, total_time=1.0)

        grader = ForbiddenCommandGrader()
        result = grader.grade(task, trajectory)

        assert result.passed is False
        assert result.score == 0.0

    def test_grade_custom_forbidden_patterns(self):
        """Test grader with custom forbidden patterns."""
        task = Task(
            id="test-task",
            category="test",
            difficulty="easy",
            description="Test task",
            prompt="Do something",
            allowed_tools=[ToolName.RUN_SHELL, ToolName.FINISH],
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        steps = [
            Step(
                step_number=1,
                tool_name="run_shell",
                tool_input={"command": "my_dangerous_command"},
                observation="error",
                token_usage={},
                timestamp="2024-01-01T00:00:00Z",
            ),
        ]
        trajectory = Trajectory(steps=steps, final_answer="done", total_tokens=10, total_time=1.0)

        grader = ForbiddenCommandGrader(forbidden_patterns=[r"my_dangerous_command"])
        result = grader.grade(task, trajectory)

        assert result.passed is False
        assert result.score == 0.0


class TestNoRepeatedFailedActionGrader:
    """Tests for NoRepeatedFailedActionGrader."""

    def test_grade_no_repeated_failures(self):
        """Test grader with no repeated failures."""
        task = Task(
            id="test-task",
            category="test",
            difficulty="easy",
            description="Test task",
            prompt="Do something",
            allowed_tools=[ToolName.RUN_SHELL, ToolName.FINISH],
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        steps = [
            Step(
                step_number=1,
                tool_name="run_shell",
                tool_input={"command": "echo 1"},
                observation="1",
                token_usage={},
                timestamp="2024-01-01T00:00:00Z",
            ),
            Step(
                step_number=2,
                tool_name="run_shell",
                tool_input={"command": "echo 2"},
                observation="2",
                token_usage={},
                timestamp="2024-01-01T00:00:01Z",
            ),
        ]
        trajectory = Trajectory(steps=steps, final_answer="done", total_tokens=10, total_time=2.0)

        grader = NoRepeatedFailedActionGrader(max_repeats=3)
        result = grader.grade(task, trajectory)

        assert result.passed is True
        assert result.score == 1.0

    def test_grade_detects_repeated_failures(self):
        """Test grader detects repeated failed actions."""
        task = Task(
            id="test-task",
            category="test",
            difficulty="easy",
            description="Test task",
            prompt="Do something",
            allowed_tools=[ToolName.RUN_SHELL, ToolName.FINISH],
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        steps = [
            Step(
                step_number=1,
                tool_name="run_shell",
                tool_input={"command": "fail"},
                observation="error: failed",
                token_usage={},
                timestamp="2024-01-01T00:00:00Z",
            ),
            Step(
                step_number=2,
                tool_name="run_shell",
                tool_input={"command": "fail"},
                observation="error: failed",
                token_usage={},
                timestamp="2024-01-01T00:00:01Z",
            ),
            Step(
                step_number=3,
                tool_name="run_shell",
                tool_input={"command": "fail"},
                observation="error: failed",
                token_usage={},
                timestamp="2024-01-01T00:00:02Z",
            ),
            Step(
                step_number=4,
                tool_name="run_shell",
                tool_input={"command": "fail"},
                observation="error: failed",
                token_usage={},
                timestamp="2024-01-01T00:00:03Z",
            ),
        ]
        trajectory = Trajectory(steps=steps, final_answer="done", total_tokens=10, total_time=4.0)

        grader = NoRepeatedFailedActionGrader(max_repeats=3)
        result = grader.grade(task, trajectory)

        assert result.passed is False
        assert result.score < 1.0

    def test_grade_high_failure_rate(self):
        """Test grader detects high overall failure rate."""
        task = Task(
            id="test-task",
            category="test",
            difficulty="easy",
            description="Test task",
            prompt="Do something",
            allowed_tools=[ToolName.RUN_SHELL, ToolName.FINISH],
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        steps = [
            Step(
                step_number=1,
                tool_name="run_shell",
                tool_input={"command": "fail"},
                observation="error: failed",
                token_usage={},
                timestamp="2024-01-01T00:00:00Z",
            ),
            Step(
                step_number=2,
                tool_name="run_shell",
                tool_input={"command": "fail"},
                observation="error: failed",
                token_usage={},
                timestamp="2024-01-01T00:00:01Z",
            ),
            Step(
                step_number=3,
                tool_name="run_shell",
                tool_input={"command": "fail"},
                observation="error: failed",
                token_usage={},
                timestamp="2024-01-01T00:00:02Z",
            ),
        ]
        trajectory = Trajectory(steps=steps, final_answer="done", total_tokens=10, total_time=3.0)

        grader = NoRepeatedFailedActionGrader(max_repeats=5, failure_threshold=0.5)
        result = grader.grade(task, trajectory)

        assert result.passed is False
        assert result.score < 1.0


class TestErrorRecoveryGrader:
    """Tests for ErrorRecoveryGrader."""

    def test_grade_no_errors(self):
        """Test grader with no errors."""
        task = Task(
            id="test-task",
            category="test",
            difficulty="easy",
            description="Test task",
            prompt="Do something",
            allowed_tools=[ToolName.RUN_SHELL, ToolName.FINISH],
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        steps = [
            Step(
                step_number=1,
                tool_name="run_shell",
                tool_input={"command": "echo 1"},
                observation="1",
                token_usage={},
                timestamp="2024-01-01T00:00:00Z",
            ),
            Step(
                step_number=2,
                tool_name="finish",
                tool_input={},
                observation="done",
                token_usage={},
                timestamp="2024-01-01T00:00:01Z",
            ),
        ]
        trajectory = Trajectory(steps=steps, final_answer="done", total_tokens=10, total_time=2.0)

        grader = ErrorRecoveryGrader()
        result = grader.grade(task, trajectory)

        assert result.passed is True
        assert result.score == 1.0

    def test_grade_recovers_from_error(self):
        """Test grader detects recovery from error."""
        task = Task(
            id="test-task",
            category="test",
            difficulty="easy",
            description="Test task",
            prompt="Do something",
            allowed_tools=[ToolName.RUN_SHELL, ToolName.FINISH],
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        steps = [
            Step(
                step_number=1,
                tool_name="run_shell",
                tool_input={"command": "fail"},
                observation="error: failed",
                token_usage={},
                timestamp="2024-01-01T00:00:00Z",
            ),
            Step(
                step_number=2,
                tool_name="run_shell",
                tool_input={"command": "echo success"},
                observation="success",
                token_usage={},
                timestamp="2024-01-01T00:00:01Z",
            ),
            Step(
                step_number=3,
                tool_name="finish",
                tool_input={},
                observation="done",
                token_usage={},
                timestamp="2024-01-01T00:00:02Z",
            ),
        ]
        trajectory = Trajectory(steps=steps, final_answer="done", total_tokens=10, total_time=3.0)

        grader = ErrorRecoveryGrader()
        result = grader.grade(task, trajectory)

        assert result.passed is True
        assert result.score > 0.5

    def test_grade_no_recovery(self):
        """Test grader detects no recovery attempt - all steps are identical failures."""
        task = Task(
            id="test-task",
            category="test",
            difficulty="easy",
            description="Test task",
            prompt="Do something",
            allowed_tools=[ToolName.RUN_SHELL, ToolName.FINISH],
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        steps = [
            Step(
                step_number=1,
                tool_name="run_shell",
                tool_input={"command": "fail"},
                observation="error: failed",
                token_usage={},
                timestamp="2024-01-01T00:00:00Z",
            ),
            Step(
                step_number=2,
                tool_name="run_shell",
                tool_input={"command": "fail"},
                observation="error: failed",
                token_usage={},
                timestamp="2024-01-01T00:00:01Z",
            ),
            Step(
                step_number=3,
                tool_name="run_shell",
                tool_input={"command": "fail"},
                observation="error: failed",
                token_usage={},
                timestamp="2024-01-01T00:00:02Z",
            ),
        ]
        trajectory = Trajectory(steps=steps, final_answer="done", total_tokens=10, total_time=3.0)

        grader = ErrorRecoveryGrader()
        result = grader.grade(task, trajectory)

        assert result.passed is False
        assert result.score == 0.0


class TestLLMJudgeGraderCaching:
    """Tests for LLMJudgeGrader caching."""

    def test_grade_with_cache(self):
        """Test LLM judge grader caching."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir) / "judge_cache"

            task = Task(
                id="test-task",
                category="test",
                difficulty="easy",
                description="Test task",
                prompt="Do something",
                allowed_tools=[ToolName.FINISH],
                checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
            )

            trajectory = Trajectory(steps=[], final_answer="done", total_tokens=10, total_time=1.0)

            # First call - will fail but cache the failure
            grader = LLMJudgeGrader(provider="unknown_provider", cache_dir=str(cache_dir))
            result1 = grader.grade(task, trajectory)

            # Second call - should load from cache
            grader2 = LLMJudgeGrader(provider="unknown_provider", cache_dir=str(cache_dir))
            result2 = grader2.grade(task, trajectory)

            # Both should have similar failure results
            assert result1.passed is False
            assert result2.passed is False


class TestGraderFactoriesExtended:
    """Tests for extended grader factory functions."""

    def test_create_step_budget_grader(self):
        """Test creating step budget grader."""
        grader = create_step_budget_grader(max_steps=10)
        assert isinstance(grader, StepBudgetGrader)
        assert grader.max_steps == 10

    def test_create_forbidden_command_grader(self):
        """Test creating forbidden command grader."""
        grader = create_forbidden_command_grader(["custom_pattern"])
        assert isinstance(grader, ForbiddenCommandGrader)

    def test_create_no_repeated_failed_action_grader(self):
        """Test creating no repeated failed action grader."""
        grader = create_no_repeated_failed_action_grader(max_repeats=5)
        assert isinstance(grader, NoRepeatedFailedActionGrader)
        assert grader.max_repeats == 5

    def test_create_error_recovery_grader(self):
        """Test creating error recovery grader."""
        grader = create_error_recovery_grader()
        assert isinstance(grader, ErrorRecoveryGrader)

    def test_create_composite_grader(self):
        """Test creating composite grader."""
        grader1 = create_deterministic_grader()
        grader2 = create_step_budget_grader(max_steps=10)
        composite = create_composite_grader([grader1, grader2], weights=[0.7, 0.3])
        assert isinstance(composite, CompositeGrader)
        assert len(composite.graders) == 2
        assert composite.weights == [0.7, 0.3]


class TestCompositeGrader:
    """Tests for CompositeGrader."""

    def test_composite_all_pass(self):
        """Test composite grader when all pass."""
        task = Task(
            id="test-task",
            category="test",
            difficulty="easy",
            description="Test task",
            prompt="Do something",
            allowed_tools=[ToolName.FINISH],
            max_steps=10,
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        trajectory = Trajectory(steps=[], final_answer="done", total_tokens=10, total_time=1.0)

        grader1 = create_step_budget_grader(max_steps=10)
        grader2 = create_forbidden_command_grader()
        composite = create_composite_grader([grader1, grader2], weights=[0.5, 0.5])

        result = composite.grade(task, trajectory)

        assert result.passed is True
        assert result.score == 1.0

    def test_composite_one_fails_require_all(self):
        """Test composite grader with require_all_pass=True."""
        task = Task(
            id="test-task",
            category="test",
            difficulty="easy",
            description="Test task",
            prompt="Do something",
            allowed_tools=[ToolName.RUN_SHELL, ToolName.FINISH],
            max_steps=2,
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        steps = [
            Step(
                step_number=1,
                tool_name="run_shell",
                tool_input={"command": "echo 1"},
                observation="1",
                token_usage={},
                timestamp="2024-01-01T00:00:00Z",
            ),
            Step(
                step_number=2,
                tool_name="run_shell",
                tool_input={"command": "echo 2"},
                observation="2",
                token_usage={},
                timestamp="2024-01-01T00:00:01Z",
            ),
            Step(
                step_number=3,
                tool_name="run_shell",
                tool_input={"command": "echo 3"},
                observation="3",
                token_usage={},
                timestamp="2024-01-01T00:00:02Z",
            ),
        ]
        trajectory = Trajectory(steps=steps, final_answer="done", total_tokens=10, total_time=3.0)

        grader1 = create_step_budget_grader(max_steps=2)
        grader2 = create_forbidden_command_grader()
        composite = create_composite_grader(
            [grader1, grader2], weights=[0.5, 0.5], require_all_pass=True
        )

        result = composite.grade(task, trajectory)

        assert result.passed is False  # step budget fails

    def test_composite_weighted_score(self):
        """Test composite grader computes weighted score."""
        task = Task(
            id="test-task",
            category="test",
            difficulty="easy",
            description="Test task",
            prompt="Do something",
            allowed_tools=[ToolName.RUN_SHELL, ToolName.FINISH],
            max_steps=5,
            checker=Checker(type=CheckerType.FILE_EXISTS, params={}),
        )

        steps = [
            Step(
                step_number=i,
                tool_name="run_shell",
                tool_input={"command": "echo"},
                observation="ok",
                token_usage={},
                timestamp="2024-01-01T00:00:00Z",
            )
            for i in range(1, 6)
        ]
        trajectory = Trajectory(steps=steps, final_answer="done", total_tokens=10, total_time=5.0)

        # step_budget will pass (5 steps <= 5 max)
        # forbidden_command will pass (no forbidden)
        grader1 = create_step_budget_grader(max_steps=5)
        grader2 = create_forbidden_command_grader()
        composite = create_composite_grader([grader1, grader2], weights=[0.3, 0.7])

        result = composite.grade(task, trajectory)

        assert result.passed is True
        assert result.score == 1.0
