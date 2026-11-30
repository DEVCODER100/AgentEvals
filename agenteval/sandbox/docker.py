"""Docker-based sandbox implementation.

This sandbox uses Docker containers for true isolation. It runs commands
in a minimal Python container with no network access by default, CPU
and memory limits, and proper cleanup.
"""

import tarfile
import time
from io import BytesIO
from typing import Any

try:
    import docker
    from docker.errors import DockerException, ImageNotFound, NotFound

    DOCKER_AVAILABLE = True
except ImportError:
    docker = None
    DockerException = Exception
    ImageNotFound = Exception
    NotFound = Exception
    DOCKER_AVAILABLE = False

from agenteval.sandbox.base import Sandbox
from agenteval.tasks.models import Task


class DockerSandbox(Sandbox):
    """Docker container sandbox for isolated task execution.

    Provides strong isolation by running each task in a separate Docker
    container with configurable resource limits and no network access
    by default.

    Requires Docker to be installed and running on the host.
    """

    DEFAULT_IMAGE = "python:3.12-slim"
    DEFAULT_CPU_LIMIT = 1.0  # 1 CPU
    DEFAULT_MEMORY_LIMIT = "512m"  # 512 MB
    DEFAULT_TIMEOUT = 120  # seconds

    def __init__(
        self,
        image: str = DEFAULT_IMAGE,
        cpu_limit: float = DEFAULT_CPU_LIMIT,
        memory_limit: str = DEFAULT_MEMORY_LIMIT,
        network_disabled: bool = True,
        work_dir: str = "/workspace",
    ) -> None:
        """Initialize the Docker sandbox.

        Args:
            image: Docker image to use. Should have Python installed.
            cpu_limit: CPU limit (e.g., 1.0 = 1 CPU).
            memory_limit: Memory limit string (e.g., "512m").
            network_disabled: Whether to disable network access.
            work_dir: Working directory inside the container.
        """
        self._image = image
        self._cpu_limit = cpu_limit
        self._memory_limit = memory_limit
        self._network_disabled = network_disabled
        self._work_dir = work_dir
        self._client: docker.DockerClient | None = None
        self._container: docker.models.containers.Container | None = None
        self._start_time: float = 0.0

    def _get_client(self) -> "docker.DockerClient":
        """Get or create Docker client."""
        if self._client is None:
            try:
                self._client = docker.from_env()
                self._client.ping()
            except DockerException as e:
                raise RuntimeError(
                    "Docker is not available. Please ensure Docker is installed "
                    "and running. Error: " + str(e)
                ) from e
        return self._client

    def _ensure_image(self) -> None:
        """Ensure the Docker image is available locally."""
        client = self._get_client()
        try:
            client.images.get(self._image)
        except ImageNotFound:
            # Try to pull the image
            print(f"Pulling Docker image: {self._image}")
            client.images.pull(self._image)

    def setup(self, task: Task) -> None:
        """Set up the sandbox with task fixtures.

        Creates a new container and writes fixture files to it.
        """
        self._ensure_image()
        client = self._get_client()

        # Create container with resource limits
        host_config = client.api.create_host_config(
            cpu_quota=int(self._cpu_limit * 100000),
            cpu_period=100000,
            mem_limit=self._memory_limit,
            network_mode="none" if self._network_disabled else "bridge",
            pids_limit=100,  # Prevent fork bombs
            tmpfs={"/tmp": "size=100m,noexec,nosuid"},
            read_only=False,
            auto_remove=False,
        )

        self._container = client.containers.create(
            image=self._image,
            command="sleep infinity",  # Keep container running
            working_dir=self._work_dir,
            host_config=host_config,
            detach=True,
        )

        self._container.start()
        self._start_time = time.time()

        # Create workspace directory
        self._container.exec_run(f"mkdir -p {self._work_dir}", workdir=self._work_dir)

        # Write fixture files using tar streaming
        for fixture in task.fixtures:
            self._write_file_to_container(fixture.path, fixture.content)

    def _write_file_to_container(self, path: str, content: str) -> None:
        """Write a file to the container using tar streaming."""
        if self._container is None:
            raise RuntimeError("Container not created. Call setup() first.")

        # Create tar archive in memory
        tar_stream = BytesIO()
        with tarfile.open(fileobj=tar_stream, mode="w") as tar:
            data = content.encode("utf-8")
            tarinfo = tarfile.TarInfo(name=path)
            tarinfo.size = len(data)
            tarinfo.mode = 0o644
            tar.addfile(tarinfo, BytesIO(data))

        tar_stream.seek(0)

        # Put archive in container
        self._container.put_archive(self._work_dir, tar_stream)

    def execute(self, command: str, timeout: int | None = None) -> dict[str, Any]:
        """Execute a shell command in the container.

        Args:
            command: The shell command to execute.
            timeout: Optional timeout in seconds.

        Returns:
            Dict with 'exit_code', 'stdout', 'stderr', and 'timed_out' flag.
        """
        if self._container is None:
            raise RuntimeError("Container not created. Call setup() first.")

        timeout = timeout or self.DEFAULT_TIMEOUT

        try:
            exec_result = self._container.exec_run(
                ["sh", "-c", command],
                workdir=self._work_dir,
                timeout=timeout,
                demux=True,
            )

            stdout = exec_result.output[0].decode("utf-8") if exec_result.output[0] else ""
            stderr = exec_result.output[1].decode("utf-8") if exec_result.output[1] else ""

            return {
                "exit_code": exec_result.exit_code,
                "stdout": stdout,
                "stderr": stderr,
                "timed_out": False,
            }
        except Exception as e:
            # Handle timeout or other errors
            error_msg = str(e)
            if "timeout" in error_msg.lower():
                return {
                    "exit_code": -1,
                    "stdout": "",
                    "stderr": f"Command timed out after {timeout}s",
                    "timed_out": True,
                }
            return {
                "exit_code": -1,
                "stdout": "",
                "stderr": f"Execution error: {error_msg}",
                "timed_out": False,
            }

    def read_file(self, path: str) -> str:
        """Read a file from the container.

        Args:
            path: Path relative to container workspace.

        Returns:
            File contents as string.

        Raises:
            FileNotFoundError: If the file doesn't exist.
        """
        if self._container is None:
            raise RuntimeError("Container not created. Call setup() first.")

        try:
            # Use cat to read file
            result = self._container.exec_run(
                ["cat", path],
                workdir=self._work_dir,
            )
            if result.exit_code != 0:
                raise FileNotFoundError(f"File not found: {path}")
            return str(result.output.decode("utf-8"))
        except Exception as e:
            if isinstance(e, FileNotFoundError):
                raise
            raise FileNotFoundError(f"File not found: {path}") from e

    def write_file(self, path: str, content: str) -> None:
        """Write a file in the container.

        Args:
            path: Path relative to container workspace.
            content: File contents to write.
        """
        if self._container is None:
            raise RuntimeError("Container not created. Call setup() first.")

        self._write_file_to_container(path, content)

    def list_files(self, path: str = ".") -> list[str]:
        """List files in a directory within the container.

        Args:
            path: Directory path relative to workspace. Defaults to root.

        Returns:
            List of file/directory names.
        """
        if self._container is None:
            raise RuntimeError("Container not created. Call setup() first.")

        result = self._container.exec_run(
            ["ls", "-1", path],
            workdir=self._work_dir,
        )

        if result.exit_code != 0:
            return []

        output = result.output.decode("utf-8").strip()
        return output.split("\n") if output else []

    def snapshot_state(self) -> dict[str, Any]:
        """Take a snapshot of the container state.

        Returns:
            Dict with container info, elapsed time, and file listing.
        """
        if self._container is None:
            return {"status": "not_initialized"}

        elapsed = time.time() - self._start_time
        files = self.list_files()

        # Get container stats
        try:
            stats = self._container.stats(stream=False)
            memory_usage = stats.get("memory_stats", {}).get("usage", 0)
            cpu_usage = stats.get("cpu_stats", {}).get("cpu_usage", {}).get("total_usage", 0)
        except Exception:
            memory_usage = 0
            cpu_usage = 0

        return {
            "container_id": self._container.id[:12],
            "image": self._image,
            "elapsed_seconds": elapsed,
            "files": sorted(files),
            "memory_usage_bytes": memory_usage,
            "cpu_usage_nanos": cpu_usage,
        }

    def teardown(self) -> None:
        """Clean up the container."""
        if self._container:
            try:
                self._container.stop(timeout=5)
            except Exception:
                pass
            try:
                self._container.remove(force=True)
            except Exception:
                pass
            self._container = None

        # Note: We don't close the client as it may be reused
        self._start_time = 0.0

    def __del__(self) -> None:
        """Ensure cleanup on garbage collection."""
        self.teardown()


def is_docker_available() -> bool:
    """Check if Docker is available on the host."""
    if not DOCKER_AVAILABLE:
        return False
    try:
        client = docker.from_env()
        client.ping()
        return True
    except Exception:
        return False
