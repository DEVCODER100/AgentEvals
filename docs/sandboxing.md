# Sandboxing Architecture

This document explains the security model, trade-offs, and implementation details of the AgentEval sandbox environments.

## Overview

AgentEval provides two sandbox implementations:

1. **LocalSandbox** - Uses host filesystem + subprocess (development/CI only)
2. **DockerSandbox** - Uses Docker containers (recommended for production)

## Security Trade-offs

### LocalSandbox (NOT Secure)

**Use cases:** Development, testing, CI pipelines where Docker is unavailable.

**Security limitations:**
- **No process isolation**: Commands run with the same user privileges as the test runner
- **No filesystem isolation**: Can read/write any file the test process can access
- **No network isolation**: Full network access
- **No resource limits**: No CPU, memory, or pids limits
- **Host escape**: An agent could execute arbitrary commands on the host

**Mitigations in CI:**
- Run in ephemeral CI runners (GitHub Actions, GitLab CI)
- Use dedicated build agents with minimal permissions
- Never run untrusted agent code with LocalSandbox

### DockerSandbox (Secure by Default)

**Use cases:** Production evaluations, untrusted agent code, multi-tenant environments.

**Security features:**
- **Process isolation**: Each trial runs in a separate container
- **Filesystem isolation**: Container has its own filesystem (overlay)
- **Network isolation**: Network disabled by default (`network_mode="none"`)
- **Resource limits**: Configurable CPU, memory, and pids limits
- **Read-only root filesystem**: Optional (not enabled by default for compatibility)
- **No privileged access**: Containers run as non-root user

**Remaining risks:**
- **Kernel exploits**: Container shares kernel with host
- **Docker daemon access**: Compromise of container could lead to host access via Docker socket (not mounted by default)
- **Image vulnerabilities**: Base image may have CVEs
- **Side-channel attacks**: Timing, cache-based attacks possible

## Architecture

```
+-------------------------------------------------------------+
|                        Runner                                |
+--------------------------+------------------------------------+
                           |
              +------------v------------+
              |     Sandbox Factory      |
              +------------+------------+
                           |
          +----------------+----------------+
          |                                 |
    +-----v-----+                     +-----v-----+
    | Local     |                     | Docker    |
    | Sandbox   |                     | Sandbox   |
    +-----+-----+                     +-----+-----+
          |                                 |
    +-----v-----+                     +-----v-----+
    | Temp Dir  |                     | Container |
    | + Subproc |                     | + Docker  |
    +-----------+                     +-----------+
```

## DockerSandbox Implementation Details

### Container Configuration

```python
host_config = client.api.create_host_config(
    cpu_quota=int(cpu_limit * 100000),  # CFS quota
    cpu_period=100000,  # CFS period
    mem_limit=memory_limit,  # Memory limit
    network_mode="none",  # No network
    pids_limit=100,  # Prevent fork bombs
    tmpfs={"/tmp": "size=100m,noexec,nosuid"},  # Secure /tmp
    read_only=False,  # Workspace must be writable
    auto_remove=False,  # Manual cleanup
)
```

### File Transfer

Files are transferred using tar streaming via `container.put_archive()` and `container.get_archive()` for efficient, atomic transfers without shell injection risks.

### Timeout Enforcement

Command timeouts are enforced at two levels:
1. **Docker exec timeout**: Container-level timeout
2. **Application timeout**: Additional safety net

### Cleanup Guarantees

```python
def teardown(self) -> None:
    if self._container:
        try:
            self._container.stop(timeout=5)
        except Exception:
            pass
        try:
            self._container.remove(force=True)
        except Exception:
            pass
```

- Containers are stopped before removal
- Force removal handles stuck containers
- `__del__` provides fallback cleanup

## Configuration Options

### DockerSandbox

| Parameter | Default | Description |
|-----------|---------|-------------|
| `image` | `python:3.12-slim` | Base Docker image |
| `cpu_limit` | `1.0` | CPU cores (CFS quota) |
| `memory_limit` | `512m` | Memory limit |
| `network_disabled` | `True` | Disable network |
| `work_dir` | `/workspace` | Container working dir |

### LocalSandbox

| Parameter | Default | Description |
|-----------|---------|-------------|
| `work_dir` | `tempfile.mkdtemp()` | Working directory |

## Recommended Practices

### For CI/CD
```bash
# Use LocalSandbox in CI (fast, no Docker-in-Docker needed)
agenteval run --sandbox local --agents mock --tasks tasks/
```

### For Production Evaluation
```bash
# Use DockerSandbox for real evaluations
agenteval run --sandbox docker --agents ollama:llama3 --tasks tasks/
```

### For Untrusted Agents
```python
# Maximum isolation
sandbox = DockerSandbox(
    network_disabled=True,
    cpu_limit=0.5,
    memory_limit="256m",
    work_dir="/workspace",
)
```

## Known Limitations

1. **No GPU support**: Current implementation doesn't expose GPUs
2. **No persistent state**: Each trial gets fresh container
3. **Image pull latency**: First run pulls base image
4. **Windows/macOS Docker Desktop**: Resource limits may behave differently
5. **Nested virtualization**: May not work in some cloud CI environments

## Future Improvements

- [ ] gVisor/Kata Containers support for stronger isolation
- [ ] GPU passthrough for ML workloads
- [ ] Seccomp/AppArmor profiles
- [ ] Read-only root filesystem option
- [ ] Custom seccomp profiles per task category
- [ ] Container image signing/verification