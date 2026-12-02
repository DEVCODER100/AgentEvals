"""ReAct (Reason-Act) agent implementation."""

import json
import time
from typing import Any

from agenteval.agents.models import Agent, AgentSandbox, LLMClient
from agenteval.sandbox.base import Sandbox
from agenteval.tasks.models import Task, ToolName, Trajectory

# Tool definitions for the LLM
TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": ToolName.READ_FILE.value,
            "description": "Read a file from the sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file relative to workspace root.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": ToolName.WRITE_FILE.value,
            "description": "Write a file to the sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file relative to workspace root.",
                    },
                    "content": {"type": "string", "description": "Content to write to the file."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": ToolName.LIST_DIR.value,
            "description": "List files in a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path relative "
                        "to workspace root. Defaults to root.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": ToolName.RUN_SHELL.value,
            "description": "Execute a shell command in the sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The shell command to execute."},
                    "timeout": {"type": "integer", "description": "Optional timeout in seconds."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": ToolName.FINISH.value,
            "description": "Finish the task with a final answer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string", "description": "The final answer or result."}
                },
                "required": ["answer"],
            },
        },
    },
]


SYSTEM_PROMPT_TEMPLATE = """You are an AI agent that solves tasks \
by reasoning and taking actions in a sandboxed environment.

## Task
{task_description}

## Instructions
{prompt}

## Available Tools
You have access to the following tools. Only use tools that are in the allowed_tools list.

{allowed_tools_description}

## Rules
1. Think step by step. For each step, provide your reasoning, then call ONE tool.
2. You have a maximum of {max_steps} steps.
3. When you have completed the task, call the `finish` tool with your final answer.
4. If a tool fails, analyze the error and try a different approach.
5. Do not repeat the same failed action.

## Sandbox State
The sandbox starts with these fixture files:
{fixtures_description}

Current working directory: /workspace
"""


class ReActAgent(Agent):
    """ReAct (Reason-Act) agent using a generic LLM client."""

    def __init__(
        self,
        llm_client: LLMClient,
        name: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> None:
        """Initialize the ReAct agent.

        Args:
            llm_client: The LLM client to use for reasoning.
            name: Optional custom name (defaults to model name).
            temperature: Sampling temperature for the LLM.
            max_tokens: Maximum tokens per completion.
        """
        self._llm_client = llm_client
        self._name = name or llm_client.model_name
        self._temperature = temperature
        self._max_tokens = max_tokens

    @property
    def name(self) -> str:
        return self._name

    def run(self, task: Task, sandbox: AgentSandbox | Sandbox) -> Trajectory:
        """Run the ReAct loop on a task."""
        start_time = time.time()

        # The runner hands us an AgentSandbox that already enforces tools/step limits
        agent_sandbox = (
            sandbox if isinstance(sandbox, AgentSandbox) else AgentSandbox(task, sandbox)
        )

        # Build system prompt
        system_prompt = self._build_system_prompt(task)

        # Initialize conversation
        messages = [
            {"role": "system", "content": system_prompt},
            # Chat APIs need at least one user turn; a system prompt alone is rejected.
            {"role": "user", "content": task.prompt},
        ]

        # Filter tools to only allowed ones
        allowed_tool_names = {t.value for t in task.allowed_tools}
        available_tools = [
            t for t in TOOL_DEFINITIONS if t["function"]["name"] in allowed_tool_names
        ]

        # ReAct loop
        while not agent_sandbox.finished and agent_sandbox.step_count < task.max_steps:
            # Get LLM response
            response = self._llm_client.complete(
                messages=messages,
                tools=available_tools,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )

            # Extract token usage from response
            token_usage = response.get("usage", {})

            # Add assistant message to conversation
            assistant_msg = {"role": "assistant", "content": response["content"]}
            if response["tool_calls"]:
                assistant_msg["tool_calls"] = response["tool_calls"]
            messages.append(assistant_msg)

            # A reply without tool calls cannot advance the task; stop instead of looping.
            if not response["tool_calls"]:
                break

            # Execute tool calls
            for tool_call in response["tool_calls"]:
                tool_name = tool_call["function"]["name"]
                tool_args: dict[str, Any] = {}

                try:
                    # Providers send arguments either as a JSON string or as an object.
                    raw = tool_call["function"]["arguments"]
                    tool_args = json.loads(raw) if isinstance(raw, str) else dict(raw)
                    agent_sandbox._check_tool_allowed(tool_name)
                    result = self._execute_tool(agent_sandbox, tool_name, tool_args)
                    # Add tool result to conversation
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call["id"],
                            "name": tool_name,
                            "content": result,
                        }
                    )
                    # Record token usage for this tool call
                    agent_sandbox._record_step(
                        tool_name,
                        tool_args,
                        result,
                        token_usage,
                    )
                    token_usage = {}  # count each model reply once, not once per tool

                    # If finish was called, mark as finished
                    if tool_name == ToolName.FINISH.value:
                        agent_sandbox.finished = True
                        agent_sandbox.final_answer = tool_args["answer"]
                except Exception as e:
                    # Add error to conversation
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call["id"],
                            "name": tool_name,
                            "content": f"Error: {e}",
                        }
                    )
                    agent_sandbox._record_step(
                        tool_name,
                        tool_args,
                        f"Error: {e}",
                        token_usage,
                    )
                    token_usage = {}

        total_time = time.time() - start_time

        # If not finished, add a default finish
        if not agent_sandbox.finished:
            agent_sandbox.finish("Step limit reached without explicit finish")

        return agent_sandbox.build_trajectory(total_time)

    def _build_system_prompt(self, task: Task) -> str:
        """Build the system prompt for the task."""
        # Describe allowed tools
        tool_descriptions = []
        for tool in TOOL_DEFINITIONS:
            if tool["function"]["name"] in {t.value for t in task.allowed_tools}:
                tool_descriptions.append(
                    f"- **{tool['function']['name']}**: {tool['function']['description']}"
                )
        allowed_tools_description = "\n".join(tool_descriptions) if tool_descriptions else "None"

        # Describe fixtures
        if task.fixtures:
            fixtures_desc = "\n".join(
                f"- {f.path}: {f.content[:100]}{'...' if len(f.content) > 100 else ''}"
                for f in task.fixtures
            )
        else:
            fixtures_desc = "No fixture files."

        return SYSTEM_PROMPT_TEMPLATE.format(
            task_description=task.description,
            prompt=task.prompt,
            allowed_tools_description=allowed_tools_description,
            max_steps=task.max_steps,
            fixtures_description=fixtures_desc,
        )

    def _execute_tool(
        self,
        agent_sandbox: AgentSandbox,
        tool_name: str,
        tool_args: dict[str, Any],
    ) -> str:
        """Execute a tool and return the observation.

        Uses the underlying sandbox directly to avoid double step recording.
        The ReAct loop handles step recording with token usage.
        """
        # Access the underlying sandbox
        sandbox = agent_sandbox.sandbox

        if tool_name == ToolName.READ_FILE.value:
            content = sandbox.read_file(tool_args["path"])
            return f"File content:\n{content}"

        elif tool_name == ToolName.WRITE_FILE.value:
            sandbox.write_file(tool_args["path"], tool_args["content"])
            return f"Successfully wrote to {tool_args['path']}"

        elif tool_name == ToolName.LIST_DIR.value:
            path = tool_args.get("path", ".")
            files = sandbox.list_files(path)
            if files:
                return "Files:\n" + "\n".join(files)
            return "(empty directory)"

        elif tool_name == ToolName.RUN_SHELL.value:
            result = sandbox.execute(
                tool_args["command"],
                tool_args.get("timeout"),
            )
            output = f"Exit code: {result['exit_code']}\n"
            if result["stdout"]:
                output += f"Stdout:\n{result['stdout']}\n"
            if result["stderr"]:
                output += f"Stderr:\n{result['stderr']}\n"
            if result.get("timed_out"):
                output += "[TIMED OUT]"
            return output

        elif tool_name == ToolName.FINISH.value:
            # Don't call finish here - let the loop handle step recording
            # Just return the answer, the loop will call finish after recording
            return f"Task finished with answer: {tool_args['answer']}"

        else:
            raise ValueError(f"Unknown tool: {tool_name}")
