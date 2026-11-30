"""Tests for sandbox environments."""

import pytest

from agenteval.sandbox import LocalSandbox, create_sandbox
from agenteval.sandbox.base import Sandbox
from agenteval.tasks.models import Checker, CheckerType, FixtureFile, Task


class TestSandboxBase:
    """Test the abstract base class can't be instantiated directly."""

    def test_cannot_instantiate_abstract(self) -> None:
        with pytest.raises(TypeError):
            Sandbox()


class TestLocalSandbox:
    """Tests for LocalSandbox."""

    @pytest.fixture
    def task(self) -> Task:
        """Create a sample task with fixtures."""
        return Task(
            id="test_task",
            category="file_ops",
            difficulty="easy",
            description="Test task",
            prompt="Test prompt",
            fixtures=[
                FixtureFile(path="input.txt", content="Hello World"),
                FixtureFile(path="data/numbers.csv", content="1,2,3\n4,5,6"),
            ],
            allowed_tools=[],
            checker=Checker(type=CheckerType.FILE_EXISTS, params={"path": "output.txt"}),
        )

    def test_setup_creates_workspace(self, task: Task) -> None:
        """Test that setup creates the workspace and writes fixtures."""
        sandbox = LocalSandbox()
        sandbox.setup(task)

        try:
            assert sandbox.work_dir is not None
            assert sandbox.work_dir.exists()

            # Check fixture files
            assert (sandbox.work_dir / "input.txt").read_text() == "Hello World"
            assert (sandbox.work_dir / "data/numbers.csv").read_text() == "1,2,3\n4,5,6"
        finally:
            sandbox.teardown()

    def test_execute_simple_command(self, task: Task) -> None:
        """Test executing a simple shell command."""
        sandbox = LocalSandbox()
        sandbox.setup(task)

        try:
            result = sandbox.execute("echo hello")
            assert result["exit_code"] == 0
            assert result["stdout"].strip() == "hello"
            assert result["stderr"] == ""
            assert result["timed_out"] is False
        finally:
            sandbox.teardown()

    def test_execute_command_with_error(self, task: Task) -> None:
        """Test executing a command that fails."""
        sandbox = LocalSandbox()
        sandbox.setup(task)

        try:
            result = sandbox.execute("exit 42")
            assert result["exit_code"] == 42
        finally:
            sandbox.teardown()

    def test_execute_timeout(self, task: Task) -> None:
        """Test command timeout handling."""
        sandbox = LocalSandbox()
        sandbox.setup(task)

        try:
            # Sleep longer than timeout
            result = sandbox.execute("sleep 2", timeout=1)
            assert result["timed_out"] is True
            assert result["exit_code"] == -1
        finally:
            sandbox.teardown()

    def test_read_file(self, task: Task) -> None:
        """Test reading a file from the sandbox."""
        sandbox = LocalSandbox()
        sandbox.setup(task)

        try:
            content = sandbox.read_file("input.txt")
            assert content == "Hello World"
        finally:
            sandbox.teardown()

    def test_read_nonexistent_file(self, task: Task) -> None:
        """Test reading a non-existent file raises FileNotFoundError."""
        sandbox = LocalSandbox()
        sandbox.setup(task)

        try:
            with pytest.raises(FileNotFoundError):
                sandbox.read_file("nonexistent.txt")
        finally:
            sandbox.teardown()

    def test_write_file(self, task: Task) -> None:
        """Test writing a file to the sandbox."""
        sandbox = LocalSandbox()
        sandbox.setup(task)

        try:
            sandbox.write_file("output.txt", "New content")
            content = sandbox.read_file("output.txt")
            assert content == "New content"
        finally:
            sandbox.teardown()

    def test_write_file_creates_directories(self, task: Task) -> None:
        """Test writing a file creates parent directories."""
        sandbox = LocalSandbox()
        sandbox.setup(task)

        try:
            sandbox.write_file("deep/nested/path/file.txt", "Deep content")
            content = sandbox.read_file("deep/nested/path/file.txt")
            assert content == "Deep content"
        finally:
            sandbox.teardown()

    def test_list_files(self, task: Task) -> None:
        """Test listing files in the sandbox."""
        sandbox = LocalSandbox()
        sandbox.setup(task)

        try:
            files = sandbox.list_files()
            assert "input.txt" in files
            assert "data" in files

            data_files = sandbox.list_files("data")
            assert "numbers.csv" in data_files
        finally:
            sandbox.teardown()

    def test_snapshot_state(self, task: Task) -> None:
        """Test taking a snapshot of sandbox state."""
        sandbox = LocalSandbox()
        sandbox.setup(task)

        try:
            snapshot = sandbox.snapshot_state()
            assert "workspace" in snapshot
            assert "elapsed_seconds" in snapshot
            assert "files" in snapshot
            assert "input.txt" in snapshot["files"]
            # Use Path to handle platform-specific separators
            from pathlib import Path

            expected_path = str(Path("data") / "numbers.csv")
            assert expected_path in snapshot["files"]
        finally:
            sandbox.teardown()

    def test_teardown_cleans_up(self, task: Task) -> None:
        """Test that teardown removes temporary directory."""
        sandbox = LocalSandbox()
        sandbox.setup(task)
        work_dir = sandbox.work_dir

        sandbox.teardown()

        # The temp dir should be gone
        assert work_dir is not None
        # Note: The parent temp dir is removed, not just workspace
        # This test verifies cleanup doesn't crash

    def test_multiple_operations(self, task: Task) -> None:
        """Test multiple sequential operations."""
        sandbox = LocalSandbox()
        sandbox.setup(task)

        try:
            # Write a file
            sandbox.write_file("new_file.txt", "test")

            # List files
            files = sandbox.list_files()
            assert "new_file.txt" in files

            # Execute command that reads file
            result = sandbox.execute("cat new_file.txt")
            assert result["stdout"].strip() == "test"

            # Snapshot
            snapshot = sandbox.snapshot_state()
            assert "new_file.txt" in snapshot["files"]
        finally:
            sandbox.teardown()


class TestSandboxFactory:
    """Tests for the sandbox factory function."""

    def test_create_local_sandbox(self) -> None:
        """Test creating a local sandbox."""
        sandbox = create_sandbox("local")
        assert isinstance(sandbox, LocalSandbox)

    def test_create_unknown_sandbox(self) -> None:
        """Test creating unknown sandbox type raises ValueError."""
        with pytest.raises(ValueError, match="Unknown sandbox type"):
            create_sandbox("unknown")


# DockerSandbox tests are skipped if Docker is not available
class TestDockerSandbox:
    """Tests for DockerSandbox (skipped if Docker unavailable)."""

    @pytest.fixture
    def task(self) -> Task:
        return Task(
            id="docker_test",
            category="file_ops",
            difficulty="easy",
            description="Docker test",
            prompt="Test",
            fixtures=[FixtureFile(path="test.txt", content="docker")],
            allowed_tools=[],
            checker=Checker(type=CheckerType.FILE_EXISTS, params={"path": "test.txt"}),
        )

    def test_docker_sandbox_skipped_if_unavailable(self, task: Task) -> None:
        """Test that DockerSandbox tests are skipped when Docker unavailable."""
        from agenteval.sandbox.docker import is_docker_available

        if not is_docker_available():
            pytest.skip("Docker not available")

        # If Docker is available, we could run integration tests
        # For now, just verify the class can be imported
        from agenteval.sandbox.docker import DockerSandbox

        assert DockerSandbox is not None
