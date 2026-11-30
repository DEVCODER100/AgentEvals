# Contributing to AgentEval

Thank you for your interest in contributing! This document outlines the process and standards for contributing to AgentEval.

## Getting Started

### Development Setup

```bash
# Clone the repository
git clone https://github.com/USER/REPO.git
cd REPO

# Create virtual environment (Windows: use .venv\Scripts\activate)
uv venv && source .venv/bin/activate

# Install in development mode with all dependencies
uv pip install -e ".[dev,dashboard]"

# Install pre-commit hooks
pre-commit install
```

### Windows Development Notes

On Windows, AgentEval automatically handles encoding for Unicode characters:

- **UTF-8 Output**: The framework forces UTF-8 encoding for stdout/stderr to handle Unicode
- **ASCII-Safe Scripts**: Regression gate scripts use `[PASS]`/`[WARN]`/`[FAIL]` instead of emoji
- **Path Handling**: Use forward slashes or escape backslashes in Python paths

```powershell
# PowerShell equivalent
.\.venv\Scripts\Activate.ps1
pytest -v
```

### Running Tests

```bash
# Clone the repository
git clone https://github.com/USER/REPO.git
cd REPO

# Create virtual environment
uv venv && source .venv/bin/activate

# Install in development mode with all dependencies
uv pip install -e ".[dev,dashboard]"

# Install pre-commit hooks
pre-commit install
```

### Running Tests

```bash
# Run all tests
pytest -v

# Run with coverage
pytest --cov=agenteval --cov-report=term-missing

# Run specific test file
pytest tests/test_metrics.py -v

# Run only unit tests (skip integration)
pytest -m "not integration"
```

### Code Quality

Before submitting, ensure:

```bash
# Lint
ruff check .

# Type check
mypy .

# Format
ruff format .
```

All three must pass in CI.

## Contribution Workflow

1. **Fork** the repository
2. **Create a branch** for your change: `git checkout -b feature/my-feature`
3. **Make changes** with tests
4. **Run tests and quality checks** locally
5. **Commit** with clear messages
6. **Push** and open a Pull Request

## Code Standards

### Python Style

- Follow PEP 8 (enforced by ruff)
- Type hints required for all public functions
- Docstrings for all public classes and functions (Google style)
- Maximum line length: 100 characters

### Architecture Principles

- Keep module boundaries clean (see CLAUDE.md)
- No circular dependencies
- Prefer composition over inheritance
- Small, focused functions with clear responsibilities

### Testing

- Write tests for all new functionality
- Use MockAgent for deterministic tests
- Mock external dependencies (APIs, Docker)
- Aim for >90% coverage on new code
- Test edge cases and error conditions

### Commits

- One logical change per commit
- Clear, imperative commit messages:
  ```
  Add pass^k consistency metric

  Implements the pass^k metric for measuring agent consistency
  across multiple trials. Includes bootstrap CI computation.
  ```
- Reference issues: `Fixes #123`

## Adding New Features

### New Task

1. Add YAML file to `tasks/` (or appropriate subdirectory)
2. Include fixtures in `tasks/fixtures/<task_id>/`
3. Test with `agenteval list-tasks` and `agenteval run --agents mock`
4. Add to benchmark suite if applicable

### New Agent

1. Implement `Agent` interface in `agenteval/agents/`
2. Add factory function in `agenteval/agents/__init__.py`
3. Add CLI parsing in `agenteval/runner/runner.py`
4. Write tests using mocked dependencies
5. Document in README

### New Grader

1. Implement `Grader` interface in `agenteval/graders/`
2. Add factory in `agenteval/graders/__init__.py`
3. Write comprehensive tests
4. Document in `docs/judge_limitations.md` if LLM-based

### New Metric

1. Add to `agenteval/metrics/core.py` or `stats.py`
2. Export in `agenteval/metrics/__init__.py`
3. Add tests with hand-computed expected values
4. Document formula in `docs/metrics.md`

## Pull Request Checklist

- [ ] Tests pass locally (`pytest -v`)
- [ ] Lint passes (`ruff check .`)
- [ ] Type check passes (`mypy .`)
- [ ] New code has tests
- [ ] Documentation updated if needed
- [ ] Changelog entry added (if significant)
- [ ] No hardcoded secrets or API keys
- [ ] Commit messages are clear

## Reporting Issues

When reporting bugs, include:

1. **Environment**: OS, Python version, AgentEval version
2. **Steps to reproduce**: Minimal example
3. **Expected behavior**
4. **Actual behavior**
5. **Logs/error messages**

For feature requests, explain:
- The problem you're solving
- Proposed solution
- Alternatives considered

## Code Review

Reviews focus on:
- Correctness and edge cases
- Test coverage
- Code clarity and maintainability
- Performance implications
- Security (especially sandbox-related)

## Release Process

Maintainers handle releases:
1. Update version in `pyproject.toml`
2. Update `CHANGELOG.md`
3. Create git tag
4. GitHub Actions builds and publishes to PyPI

## Community

- Be respectful and inclusive
- Help others learn
- Assume good intent
- Follow the [Code of Conduct](CODE_OF_CONDUCT.md)

## Questions?

Open a GitHub Discussion or issue for any questions about contributing.