# AgentEval Design Documentation

This document explains the key architectural decisions, trade-offs, and limitations of AgentEval.

## Table of Contents

1. [Core Design Philosophy](#core-design-philosophy)
2. [Architecture Overview](#architecture-overview)
3. [Key Design Decisions](#key-design-decisions)
4. [Limitations](#limitations)
5. [Future Considerations](#future-considerations)

---

## Core Design Philosophy

### 1. Reproducibility First

Agent evaluations are inherently non-deterministic. AgentEval addresses this by:
- Running multiple trials per task-agent combination
- Using fixed seeds for reproducibility
- Recording complete trajectories for debugging
- Providing statistical confidence intervals

### 2. Sandbox Isolation

Agents must execute in isolated environments to:
- Prevent interference between trials
- Protect the host system
- Enable fair comparison (same environment)
- Support both local development and production security

### 3. Extensibility

The framework is designed for extension:
- Plugin architecture for agents, graders, sandboxes
- External agent adapter for any custom agent
- Clear interfaces with minimal assumptions

### 4. Transparency

All results are stored in SQLite with full trajectory data:
- No hidden metrics or computed scores
- Raw data available for custom analysis
- Dashboard is read-only visualization layer

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         CLI (typer)                             │
└─────────────────────────┬───────────────────────────────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        ▼                 ▼                 ▼
┌───────────────┐ ┌───────────────┐ ┌───────────────┐
│   Runner      │ │  Report Gen   │ │  Dashboard    │
│  (orchestrator)│ │  (markdown/   │ │  (Streamlit)  │
└───────┬───────┘ │   HTML)       │ └───────┬───────┘
        │         └───────┬───────┘         │
        ▼                 ▼                 ▼
┌─────────────────────────────────────────────────────────────────┐
│                      SQLite Storage                             │
│  runs, trials, trajectories, gradings, metrics (computed)      │
└─────────────────────────┬───────────────────────────────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        ▼                 ▼                 ▼
┌───────────────┐ ┌───────────────┐ ┌───────────────┐
│    Tasks      │ │    Agents     │ │   Sandboxes   │
│  (YAML specs) │ │  (interfaces) │ │  (isolated)   │
└───────────────┘ └───────────────┘ └───────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        ▼                 ▼                 ▼
┌───────────────┐ ┌───────────────┐ ┌───────────────┐
│   MockAgent   │ │  ReActAgent   │ │ ExternalAgent │
│  (deterministic)│ │ (LLMClient)   │ │  (CLI/HTTP)   │
└───────────────┘ └───────┬───────┘ └───────────────┘
                          │
                 ┌────────┴────────┐
                 ▼                 ▼
          ┌────────────┐    ┌────────────┐
          │ OllamaClient│    │AnthropicClient│
          └────────────┘    └────────────┘
```

---

## Key Design Decisions

### 1. SQLite for Storage

**Decision**: Use SQLite as the primary storage backend.

**Rationale**:
- Zero-configuration, file-based
- ACID transactions for reliability
- SQL queries for flexible analysis
- Portable across systems
- No external dependencies

**Trade-offs**:
- Not suitable for massive scale (>100k trials)
- Concurrent writes require care (WAL mode used)
- No built-in replication

### 2. YAML for Task Specifications

**Decision**: Tasks defined as YAML files with a defined schema.

**Rationale**:
- Human-readable and editable
- Version controllable
- Supports complex nested structures
- Native support in Python via PyYAML

**Schema Design**:
```yaml
id: unique identifier
category: grouping for analysis
difficulty: easy/medium/hard
prompt: natural language instruction
setup: files to create in sandbox
checker: deterministic success criteria
max_steps: step budget
timeout_seconds: wall-clock limit
allowed_tools: subset of available tools
```

### 3. Agent Interface

**Decision**: Abstract base class with `run(task, sandbox) -> Trajectory`.

**Rationale**:
- Simple contract enabling any implementation
- Trajectory captures full execution history
- Enables trajectory-based graders
- Supports both sync and async agents

**Trajectory Structure**:
```python
Trajectory:
  - steps: List[Step]
  - total_tokens: int
  - total_time: float
  - cost_usd: float
  - final_answer: str
```

### 4. Sandbox Abstraction

**Decision**: Two implementations behind a common interface.

| Feature | LocalSandbox | DockerSandbox |
|---------|-------------|---------------|
| Isolation | Process only | Container |
| Security | Low | High |
| Speed | Fast | Slower (pull, start) |
| CI-friendly | Yes | Needs Docker |
| Resource limits | None | CPU, memory, pids |

**Security Model**: LocalSandbox explicitly documented as NOT secure. Users must choose DockerSandbox for untrusted agents.

### 5. Grader Pipeline

**Decision**: Composable graders with a unified interface.

**Grader Types**:
1. **Deterministic** - Objective checks (file exists, content matches)
2. **Trajectory** - Process quality (step budget, loops, recovery)
3. **LLM Judge** - Subjective quality (reasoning, creativity)

**Composite Grader**: Combines multiple graders with weights or "all must pass" logic.

### 6. Metrics Design

**pass@1**: Mean success rate across trials. Standard but insufficient alone.

**pass^k**: Fraction of tasks solved in ALL k trials. Measures consistency.

**Bootstrap CIs**: Non-parametric confidence intervals for success rates.
- Resamples trials with replacement
- Percentile method (2.5th, 97.5th)
- 1000 resamples default

**Paired Bootstrap**: For comparing two agents on the same tasks.
- Resamples task indices (not individual trials)
- Preserves correlation between agents
- Tests if difference is statistically significant

### 7. Cost Estimation

**Decision**: Token-based cost estimation with configurable price table.

**Implementation**:
- LLMClients return token counts (input/output)
- Price table maps model → $/1M tokens
- Cost computed per trial, aggregated in metrics
- Configurable via environment variable or config file

### 8. External Agent Contract

**Decision**: JSON-over-stdin/stdout (CLI) or JSON-over-HTTP.

**Protocol**:
```json
// Request
{
  "task": {...},
  "sandbox": {"type": "local", "work_dir": "/tmp/..."},
  "tools": ["read_file", "write_file", ...]
}

// Response (streaming)
{"type": "tool_call", "tool": "write_file", "args": {...}}
{"type": "tool_result", "output": "..."}
{"type": "finish", "answer": "Done"}
```

This enables evaluating ANY agent without code changes.

---

## Limitations

### 1. Task Scope

- **Small benchmark**: Current task set is limited (~10 tasks)
- **Domain bias**: Focused on file operations, data extraction, reasoning
- **No interactive tasks**: All tasks are single-prompt, multi-step
- **No long-horizon**: Max steps typically <20

### 2. Sandbox Limitations

- **No GPU**: Cannot evaluate agents requiring GPU
- **No persistent state**: Each trial starts fresh
- **Docker-in-Docker**: CI environments may not support DockerSandbox
- **Windows/macOS**: Resource limits behave differently on Docker Desktop

### 3. LLM Judge Limitations

Documented in detail in [judge_limitations.md](judge_limitations.md):

- Self-consistency bias
- Positional bias
- Calibration issues
- Context window limits
- Cost/latency overhead
- Non-deterministic outputs

### 4. Metrics Limitations

- **Bootstrap assumptions**: Assumes trials are exchangeable
- **Small sample bias**: CIs unreliable with <10 trials
- **No multiple comparison correction**: Comparing many agents inflates false positives
- **Cost estimates**: Based on list prices, not actual API costs

### 5. Scalability

- **Sequential trial execution** within a worker
- **Thread pool** for parallelism (GIL limits CPU-bound work)
- **SQLite** not designed for high-concurrency writes
- **No distributed execution**: Single machine only

### 6. Reproducibility Gaps

- **Model updates**: API models change over time
- **Environment drift**: Python packages, OS updates
- **Hardware variance**: Latency varies by machine
- **Network variability**: API latency affects timing

---

## Future Considerations

### High Priority

1. **Distributed runner**: Support for multi-machine evaluation
2. **Task library expansion**: 50+ tasks across more domains
3. **Better LLM judge**: Structured output, calibration, human alignment
4. **GPU sandbox support**: For ML agent evaluation

### Medium Priority

1. **Web UI**: Beyond Streamlit dashboard
2. **Results API**: REST API for querying results
3. **Task generation**: LLM-assisted task creation
4. **Agent registry**: Discover and share agent implementations

### Low Priority

1. **gVisor/Kata**: Stronger sandbox isolation
2. **Time-travel debugging**: Replay trajectories step by step
3. **Auto-formalization**: Convert natural language tasks to formal specs
4. **Cross-framework**: Support LangChain, AutoGen, CrewAI natively

---

## Design Principles Summary

| Principle | Implementation |
|-----------|----------------|
| Reproducibility | Fixed seeds, multiple trials, full trajectories |
| Isolation | Sandbox abstraction, Docker by default |
| Extensibility | Abstract interfaces, external agent adapter |
| Transparency | SQLite storage, raw data access |
| Statistical rigor | Bootstrap CIs, paired comparisons |
| Developer experience | Typer CLI, rich output, comprehensive tests |
| Security | Explicit threat model, secure defaults |

---

## References

- [Sandboxing Architecture](sandboxing.md)
- [LLM Judge Limitations](judge_limitations.md)
- [Metrics Methodology](metrics.md)
- [External Agent Contract](external_agent_contract.md)