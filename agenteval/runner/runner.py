"""Main runner for AgentEval evaluations."""

import concurrent.futures
import os
import shlex
import sqlite3
import subprocess
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

from agenteval.agents import Agent, create_mock_agent
from agenteval.agents.external import (
    ExternalAgentConfig,
    create_external_agent,
)
from agenteval.agents.llm_clients import LLMClientConfig, create_llm_client
from agenteval.agents.models import AgentSandbox
from agenteval.agents.react import ReActAgent
from agenteval.graders import DeterministicGrader
from agenteval.graders.deepeval_judge import GRADER_NAME, create_judge
from agenteval.sandbox import Sandbox, create_sandbox
from agenteval.storage import (
    find_matching_run,
    get_completed_trials,
    get_db_connection,
    init_db,
    insert_grader_result,
    insert_run,
    insert_trajectory_step,
    insert_trial,
    update_run_status,
    update_trial_completed,
    update_trial_failed,
    update_trial_started,
    update_trial_timeout,
)
from agenteval.tasks import Task, load_tasks
from agenteval.tasks.models import Trajectory


@dataclass
class RunnerConfig:
    """Configuration for the runner."""

    # Agent specifications like "mock", "ollama:llama3",
    # "anthropic:claude-3-5-sonnet-20241022", "cli:python my_agent.py",
    # "http:http://localhost:8080"
    agents: list[str]
    tasks_dir: Path
    trials: int = 1
    sandbox_type: str = "local"
    out_db: Path = Path("results.db")
    workers: int = 1
    max_cost: float | None = None
    resume: bool = False
    seed: int = 42
    task_ids: list[str] | None = None  # None means every task in tasks_dir
    judge: str | None = None  # "ollama:<model>" or "anthropic:<model>", extra score only


@dataclass
class RunResult:
    """Result of a run."""

    run_id: int
    total_trials: int
    completed: int
    failed: int
    timeout: int
    error: int
    total_cost: float
    total_time: float


class Runner:
    """Executes agent evaluations across tasks and trials."""

    def __init__(self, config: RunnerConfig):
        self.config = config
        # Built first, so a bad judge setting fails before any trial runs.
        self._judge = create_judge(config.judge) if config.judge else None
        self.conn = init_db(config.out_db)
        self._run_id: int | None = None
        self._total_cost = 0.0
        self._start_time = time.time()
        self._git_commit = self._get_git_commit()
        self._framework_version = "0.1.0"
        self._closed = False

    def close(self) -> None:
        """Close the database connection."""
        # getattr: __init__ may have failed before the connection existed.
        if getattr(self, "conn", None) and not self._closed:
            self.conn.close()
            self._closed = True

    def __del__(self) -> None:
        """Ensure connection is closed on garbage collection."""
        self.close()

    @property
    def _rid(self) -> int:
        """Current run id; raises if no run has been started (fails loudly, not with None)."""
        if self._run_id is None:
            raise RuntimeError("No active run: run id has not been set")
        return self._run_id

    def _get_git_commit(self) -> str | None:
        """Get the current git commit hash."""
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                cwd=Path.cwd(),
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except Exception:
            pass
        return None

    def _create_agent(self, agent_spec: str, base_seed: int) -> Agent:
        """Create an agent from a specification string."""
        # Format: type:config or just type
        if ":" in agent_spec:
            agent_type, config = agent_spec.split(":", 1)
        else:
            agent_type, config = agent_spec, ""

        if agent_type == "mock":
            # mock:succeed, mock:fail, mock:random:seed
            parts = config.split(":") if config else ["succeed"]
            behavior = parts[0]
            seed = int(parts[1]) if len(parts) > 1 else base_seed
            return create_mock_agent(
                name=f"mock-{behavior}", succeed=(behavior == "succeed"), seed=seed
            )

        elif agent_type == "ollama":
            # ollama:model_name
            model = config or "llama3"
            llm_config = LLMClientConfig(provider="ollama", model=model)
            llm_client = create_llm_client(llm_config)
            return ReActAgent(llm_client=llm_client, name=f"ollama:{model}")

        elif agent_type == "anthropic":
            # anthropic:model_name
            model = config or "claude-3-5-sonnet-20241022"
            llm_config = LLMClientConfig(provider="anthropic", model=model)
            llm_client = create_llm_client(llm_config)
            return ReActAgent(llm_client=llm_client, name=f"anthropic:{model}")

        elif agent_type == "cli":
            # cli:command args
            if not config:
                raise ValueError("CLI agent requires a command")
            command = shlex.split(config.replace("\\", "/") if os.name == "nt" else config)
            # Name the agent after its script, so reports do not just say "python".
            script = next((Path(a).parent.name for a in command if a.endswith(".py")), None)
            ext_config = ExternalAgentConfig(type="cli", command=command, name=script)
            return create_external_agent(ext_config)

        elif agent_type == "http":
            # http:url
            if not config:
                raise ValueError("HTTP agent requires a URL")
            ext_config = ExternalAgentConfig(type="http", url=config)
            return create_external_agent(ext_config)

        else:
            raise ValueError(f"Unknown agent type: {agent_type}")

    def _create_sandbox(self) -> Sandbox:
        """Create a sandbox instance."""
        return create_sandbox(self.config.sandbox_type)

    def _estimate_trial_cost(self, agent: Agent, task: Task) -> float:
        """Estimate cost for a single trial."""
        # For mock agents, cost is 0
        if hasattr(agent, "_behavior") or agent.name.startswith("mock"):
            return 0.0

        # For LLM-based agents, estimate based on pricing
        if hasattr(agent, "_llm_client"):
            pricing: dict[str, float] = agent._llm_client.pricing
            # Rough estimate: 1000 input + 500 output tokens per step * max_steps
            est_input = 1000 * task.max_steps
            est_output = 500 * task.max_steps
            return (est_input / 1_000_000 * pricing.get("input", 0)) + (
                est_output / 1_000_000 * pricing.get("output", 0)
            )

        # For external agents, assume 0 (we can't estimate)
        return 0.0

    def _check_cost_guard(self, additional_cost: float) -> None:
        """Check if we've exceeded the cost limit."""
        if self.config.max_cost is not None:
            if self._total_cost + additional_cost > self.config.max_cost:
                raise RuntimeError(
                    f"Cost guard triggered: estimated cost "
                    f"${self._total_cost + additional_cost:.4f} "
                    f"exceeds limit ${self.config.max_cost:.4f}"
                )

    @property
    def run_id(self) -> int | None:
        """Id of the run in progress, so a caller can follow it from another thread."""
        return self._run_id

    def _selected_tasks(self) -> list[Task]:
        """Load the task folder, keeping only the chosen ids if any were given."""
        tasks = load_tasks(self.config.tasks_dir)
        if self.config.task_ids is not None:
            tasks = [t for t in tasks if t.id in self.config.task_ids]
        if not tasks:
            raise ValueError(f"No tasks found in {self.config.tasks_dir}")
        return tasks

    def run(self) -> RunResult:
        """Execute the full evaluation run."""
        try:
            # Check for existing run if resuming
            if self.config.resume:
                agent_configs = [{"spec": spec} for spec in self.config.agents]
                existing_run_id = find_matching_run(
                    self.conn,
                    agent_configs=agent_configs,
                    task_dir=str(self.config.tasks_dir),
                    sandbox_type=self.config.sandbox_type,
                    num_trials=self.config.trials,
                    max_cost=self.config.max_cost,
                )
                if existing_run_id:
                    self._run_id = existing_run_id
                    print(f"Found existing run {self._rid} to resume")
                    return self._resume_from_existing()

            return self._run_impl()
        finally:
            self.close()

    def _resume_from_existing(self) -> RunResult:
        """Resume from an existing run by finding incomplete trials."""
        self._start_time = time.time()

        tasks = self._selected_tasks()

        # Create agents
        agents = []
        for spec in self.config.agents:
            agent = self._create_agent(spec, self.config.seed)
            agents.append(agent)

        # Get already completed trials
        completed_trials = set(get_completed_trials(self.conn, self._rid))

        # Build work items
        work_items = []
        for task in tasks:
            for agent in agents:
                for trial_idx in range(self.config.trials):
                    key = (task.id, agent.name, trial_idx)
                    if key in completed_trials:
                        continue
                    work_items.append((task, agent, trial_idx))

        if not work_items:
            print("All trials already completed (resume mode)")
            update_run_status(self.conn, self._rid, "completed")
            return self._get_run_result()

        print(f"Resuming run {self._rid}: {len(work_items)} trials to execute")

        # Execute trials
        if self.config.workers > 1:
            self._run_parallel(work_items)
        else:
            self._run_sequential(work_items)

        # Update run status
        update_run_status(self.conn, self._rid, "completed")

        return self._get_run_result()

    def _run_impl(self) -> RunResult:
        """Execute the full evaluation run (implementation)."""
        tasks = self._selected_tasks()

        # Create agents
        agents = []
        for spec in self.config.agents:
            agent = self._create_agent(spec, self.config.seed)
            agents.append(agent)

        # Prepare agent configs for storage
        agent_configs = []
        for spec in self.config.agents:
            agent_configs.append({"spec": spec})

        # Insert run record
        self._run_id = insert_run(
            self.conn,
            agent_configs=agent_configs,
            task_dir=str(self.config.tasks_dir),
            sandbox_type=self.config.sandbox_type,
            num_trials=self.config.trials,
            max_cost=self.config.max_cost,
            git_commit=self._git_commit,
            framework_version=self._framework_version,
        )

        # Get already completed trials if resuming
        completed_trials = set()
        if self.config.resume:
            completed_trials = set(get_completed_trials(self.conn, self._rid))

        # Build work items
        work_items = []
        for task in tasks:
            for agent in agents:
                for trial_idx in range(self.config.trials):
                    key = (task.id, agent.name, trial_idx)
                    if key in completed_trials:
                        continue
                    work_items.append((task, agent, trial_idx))

        if not work_items:
            print("All trials already completed (resume mode)")
            update_run_status(self.conn, self._rid, "completed")
            return self._get_run_result()

        print(f"Starting run {self._rid}: {len(work_items)} trials to execute")
        print(f"Tasks: {len(tasks)}, Agents: {len(agents)}, Trials per combo: {self.config.trials}")

        # Execute trials
        if self.config.workers > 1:
            self._run_parallel(work_items)
        else:
            self._run_sequential(work_items)

        # Update run status
        update_run_status(self.conn, self._rid, "completed")

        return self._get_run_result()

    def _run_sequential(self, work_items: list[tuple[Task, Agent, int]]) -> None:
        """Run trials sequentially."""
        for task, agent, trial_idx in work_items:
            self._execute_trial(task, agent, trial_idx)

    def _run_parallel(self, work_items: list[tuple[Task, Agent, int]]) -> None:
        """Run trials in parallel using thread pool.

        Each trial gets its own database connection for thread safety.
        """
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.config.workers) as executor:
            futures = {
                executor.submit(self._execute_trial_in_thread, task, agent, trial_idx): (
                    task,
                    agent,
                    trial_idx,
                )
                for task, agent, trial_idx in work_items
            }

            for future in concurrent.futures.as_completed(futures):
                task, agent, trial_idx = futures[future]
                try:
                    future.result()
                except Exception as e:
                    print(f"Error in trial {task.id}/{agent.name}/{trial_idx}: {e}")

    def _execute_trial(self, task: Task, agent: Agent, trial_idx: int) -> None:
        """Execute a single trial (uses shared connection for sequential mode)."""
        self._execute_trial_with_conn(self.conn, task, agent, trial_idx)

    def _execute_trial_in_thread(self, task: Task, agent: Agent, trial_idx: int) -> None:
        """Execute a single trial in a thread (creates its own DB connection)."""
        # Create a new connection for this thread
        conn = get_db_connection(self.config.out_db)
        try:
            self._execute_trial_with_conn(conn, task, agent, trial_idx)
        finally:
            conn.close()

    def _execute_trial_with_conn(
        self, conn: sqlite3.Connection, task: Task, agent: Agent, trial_idx: int
    ) -> None:
        """Execute a single trial with a specific database connection."""
        # Generate seed for this trial
        seed_key = f"{task.id}|{agent.name}|{trial_idx}".encode()
        # crc32, not hash(): hash() of strings changes on every Python start.
        trial_seed = self.config.seed + zlib.crc32(seed_key) % 1000000

        # Insert trial record
        trial_id = insert_trial(
            conn,
            run_id=self._rid,
            task_id=task.id,
            agent_name=agent.name,
            trial_index=trial_idx,
            seed=trial_seed,
        )

        # Check cost guard before starting
        est_cost = self._estimate_trial_cost(agent, task)
        self._check_cost_guard(est_cost)

        print(f"  Running trial: {task.id} / {agent.name} / {trial_idx} (seed={trial_seed})")

        # Create sandbox and agent sandbox
        sandbox = self._create_sandbox()
        agent_sandbox = AgentSandbox(task, sandbox)

        try:
            # Setup sandbox with fixtures
            sandbox.setup(task)

            # Mark trial as running
            update_trial_started(conn, trial_id)

            # Run agent
            trajectory = agent.run(task, agent_sandbox)

            # Record trajectory steps
            for step in trajectory.steps:
                insert_trajectory_step(
                    conn,
                    trial_id=trial_id,
                    step_number=step.step_number,
                    tool_name=step.tool_name,
                    tool_input=step.tool_input,
                    observation=step.observation,
                    token_usage=step.token_usage,
                    timestamp=step.timestamp,
                )

            # Grade the final sandbox state. Without this, "completed" only meant
            # "the agent didn't crash", so wrong answers were counted as passes.
            grade = DeterministicGrader().grade(task, trajectory, agent_sandbox)

            self._record_judge_score(conn, trial_id, task, trajectory, agent_sandbox)

            # Calculate actual cost
            actual_cost = self._calculate_trial_cost(agent, trajectory)
            self._total_cost += actual_cost

            # Mark trial as completed
            update_trial_completed(
                conn,
                trial_id=trial_id,
                trajectory_id=None,  # We don't have a separate trajectory table
                total_tokens=trajectory.total_tokens,
                total_time=trajectory.total_time,
                cost_usd=actual_cost,
            )

            if grade.passed:
                print(
                    f"    Completed: {trajectory.total_tokens} tokens, "
                    f"{trajectory.total_time:.2f}s, ${actual_cost:.6f}"
                )
            else:
                reason = "; ".join(grade.reasons) or "checker did not pass"
                update_trial_failed(conn, trial_id, "GradeFailed", reason)
                print(f"    Failed (GradeFailed): {reason}")

        except TimeoutError as e:
            update_trial_timeout(conn, trial_id)
            print(f"    Timeout: {e}")

        except Exception as e:
            # Classify error type
            error_type = type(e).__name__
            # Keep the steps taken before the crash, so the failure can be diagnosed.
            saved = conn.execute(
                "SELECT COUNT(*) FROM trajectory_steps WHERE trial_id = ?", (trial_id,)
            ).fetchone()[0]
            for raw_step in [] if saved else agent_sandbox.steps:
                insert_trajectory_step(conn, trial_id=trial_id, **raw_step)
            update_trial_failed(conn, trial_id, error_type, str(e))
            print(f"    Failed ({error_type}): {e}")

        finally:
            try:
                sandbox.teardown()
            except Exception:
                pass  # Best effort cleanup

    def _record_judge_score(
        self,
        conn: sqlite3.Connection,
        trial_id: int,
        task: Task,
        trajectory: Trajectory,
        agent_sandbox: AgentSandbox,
    ) -> None:
        """Save the judge's extra score. A judge failure never fails the trial."""
        if self._judge is None:
            return
        score: float | None = None
        passed = False
        try:
            result = self._judge.score(task, trajectory, agent_sandbox)
            score, passed = result.score, result.passed
            details = {"model": result.model, "reason": result.reason}
        except Exception as e:  # noqa: BLE001 - the judge is optional
            details = {"model": self._judge.model_name, "error": f"{type(e).__name__}: {e}"}
            print(f"    Judge failed: {details['error']}")
        insert_grader_result(conn, trial_id, GRADER_NAME, passed, score, details)

    def _calculate_trial_cost(self, agent: Agent, trajectory: Trajectory) -> float:
        """Calculate actual cost from trajectory token usage."""
        # For mock agents, cost is 0
        if hasattr(agent, "_behavior") or agent.name.startswith("mock"):
            return 0.0

        # For LLM-based agents, calculate from pricing
        if hasattr(agent, "_llm_client"):
            pricing: dict[str, float] = agent._llm_client.pricing
            input_tokens = 0
            output_tokens = 0
            for step in trajectory.steps:
                usage = step.token_usage or {}
                input_tokens += usage.get("input_tokens", 0)
                output_tokens += usage.get("output_tokens", 0)
            return (input_tokens / 1_000_000 * pricing.get("input", 0)) + (
                output_tokens / 1_000_000 * pricing.get("output", 0)
            )

        return 0.0

    def _get_run_result(self) -> RunResult:
        """Get summary of the run."""
        from agenteval.storage.queries import get_trial_results

        trials = get_trial_results(self.conn, self._rid)

        completed = sum(1 for t in trials if t.status == "completed")
        failed = sum(1 for t in trials if t.status == "failed")
        timeout = sum(1 for t in trials if t.status == "timeout")
        error = sum(1 for t in trials if t.status == "error")
        total_cost = sum(t.cost_usd or 0 for t in trials)

        return RunResult(
            run_id=self._rid,
            total_trials=len(trials),
            completed=completed,
            failed=failed,
            timeout=timeout,
            error=error,
            total_cost=total_cost,
            total_time=time.time() - self._start_time,
        )


def run_evaluation(config: RunnerConfig) -> RunResult:
    """Convenience function to run an evaluation."""
    runner = Runner(config)
    return runner.run()
