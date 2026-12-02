"""LLM client implementations for Ollama and Anthropic."""

import json
import os
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

from agenteval.agents.models import LLMClient


def _as_object(arguments: str | dict[str, Any]) -> dict[str, Any]:
    """Return tool arguments as a dict, whether given as JSON text or as an object."""
    if isinstance(arguments, str):
        parsed: dict[str, Any] = json.loads(arguments or "{}")
        return parsed
    return arguments


class OllamaClient(LLMClient):
    """Ollama local LLM client via HTTP API."""

    def __init__(
        self,
        model: str = "llama3",
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
    ) -> None:
        """Initialize the Ollama client.

        Args:
            model: Model name (e.g., 'llama3', 'mistral', 'codellama').
            base_url: Ollama server URL.
            timeout: Request timeout in seconds.
        """
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client = httpx.Client(timeout=timeout)

    @property
    def model_name(self) -> str:
        return f"ollama:{self._model}"

    @property
    def pricing(self) -> dict[str, float]:
        # Local models are free
        return {"input": 0.0, "output": 0.0}

    def complete(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Call Ollama chat API."""
        url = f"{self._base_url}/api/chat"

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": self._convert_messages(messages),
            "stream": False,
            "options": {"temperature": temperature},
        }

        if max_tokens:
            payload["options"]["num_predict"] = max_tokens

        if tools:
            payload["tools"] = self._convert_tools(tools)

        response = self._client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()

        return self._parse_response(data)

    def _convert_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert the agent's history to Ollama format (tool arguments as objects)."""
        converted = []
        for msg in messages:
            item: dict[str, Any] = {"role": msg["role"], "content": msg.get("content", "")}
            if msg.get("tool_calls"):
                item["tool_calls"] = [
                    {
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": _as_object(tc["function"]["arguments"]),
                        }
                    }
                    for tc in msg["tool_calls"]
                ]
            if msg["role"] == "tool" and msg.get("name"):
                item["tool_name"] = msg["name"]
            converted.append(item)
        return converted

    def _convert_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert OpenAI-style tools to Ollama format."""
        ollama_tools = []
        for tool in tools:
            if tool.get("type") == "function":
                fn = tool["function"]
                ollama_tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": fn["name"],
                            "description": fn.get("description", ""),
                            "parameters": fn.get("parameters", {}),
                        },
                    }
                )
        return ollama_tools

    def _parse_response(self, data: dict[str, Any]) -> dict[str, Any]:
        """Parse Ollama response into standard format."""
        message = data.get("message", {})
        content = message.get("content", "")

        tool_calls: list[dict[str, Any]] = []
        if "tool_calls" in message:
            for tc in message["tool_calls"]:
                # Ollama omits "type" and "id": accept any entry that names a function.
                if "function" in tc:
                    tool_calls.append(
                        {
                            "id": tc.get("id") or f"call_{len(tool_calls)}_{id(tc)}",
                            "type": "function",
                            "function": {
                                "name": tc["function"]["name"],
                                "arguments": tc["function"].get("arguments", "{}"),
                            },
                        }
                    )

        # Ollama provides usage in eval_count and prompt_eval_count
        counts = data if "prompt_eval_count" in data else data.get("usage", {})
        input_tokens = counts.get("prompt_eval_count", 0)
        output_tokens = counts.get("eval_count", 0)

        return {
            "content": content,
            "tool_calls": tool_calls,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
            "model": self.model_name,
        }

    def close(self) -> None:
        """Close the HTTP client."""
        self._client.close()

    def __del__(self) -> None:
        self.close()


class AnthropicClient(LLMClient):
    """Anthropic API client."""

    def __init__(
        self,
        model: str = "claude-3-5-sonnet-20241022",
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com",
        timeout: float = 120.0,
    ) -> None:
        """Initialize the Anthropic client.

        Args:
            model: Model name (e.g., 'claude-3-5-sonnet-20241022').
            api_key: API key (defaults to ANTHROPIC_API_KEY env var).
            base_url: API base URL.
            timeout: Request timeout in seconds.
        """
        self._model = model
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self._api_key:
            raise ValueError(
                "Anthropic API key required. Set ANTHROPIC_API_KEY env var or pass api_key."
            )
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client = httpx.Client(timeout=timeout)

    @property
    def model_name(self) -> str:
        return f"anthropic:{self._model}"

    @property
    def pricing(self) -> dict[str, float]:
        # Pricing per 1M tokens (approximate, update as needed)
        # These are example prices - check Anthropic pricing page for current rates
        pricing_map = {
            "claude-3-5-sonnet-20241022": {"input": 3.0, "output": 15.0},
            "claude-3-5-haiku-20241022": {"input": 0.8, "output": 4.0},
            "claude-3-opus-20240229": {"input": 15.0, "output": 75.0},
        }
        return pricing_map.get(self._model, {"input": 3.0, "output": 15.0})

    def complete(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Call Anthropic messages API."""
        url = f"{self._base_url}/v1/messages"

        headers = {
            "x-api-key": self._api_key or "",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

        # Convert messages to Anthropic format
        system_prompt, anthropic_messages = self._convert_messages(messages)

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": anthropic_messages,
            "max_tokens": max_tokens or 4096,
            "temperature": temperature,
        }

        if system_prompt:
            payload["system"] = system_prompt

        if tools:
            payload["tools"] = self._convert_tools(tools)

        response = self._client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        data = response.json()

        return self._parse_response(data)

    def _convert_messages(self, messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        """Split out the system prompt and translate tool calls/results to content blocks."""
        system_prompt = ""
        converted: list[dict[str, Any]] = []
        for msg in messages:
            if msg["role"] == "system":
                system_prompt = msg["content"]
            elif msg["role"] == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": msg["tool_call_id"],
                    "content": msg["content"],
                }
                # All results for one assistant turn must share a single user message.
                last = converted[-1] if converted else None
                if last and last["role"] == "user" and isinstance(last["content"], list):
                    last["content"].append(block)
                else:
                    converted.append({"role": "user", "content": [block]})
            elif msg.get("tool_calls"):
                blocks: list[dict[str, Any]] = []
                if msg.get("content"):
                    blocks.append({"type": "text", "text": msg["content"]})
                blocks.extend(
                    {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["function"]["name"],
                        "input": _as_object(tc["function"]["arguments"]),
                    }
                    for tc in msg["tool_calls"]
                )
                converted.append({"role": "assistant", "content": blocks})
            else:
                converted.append({"role": msg["role"], "content": msg["content"]})
        return system_prompt, converted

    def _convert_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert OpenAI-style tools to Anthropic format."""
        anthropic_tools = []
        for tool in tools:
            if tool.get("type") == "function":
                fn = tool["function"]
                anthropic_tools.append(
                    {
                        "name": fn["name"],
                        "description": fn.get("description", ""),
                        "input_schema": fn.get("parameters", {}),
                    }
                )
        return anthropic_tools

    def _parse_response(self, data: dict[str, Any]) -> dict[str, Any]:
        """Parse Anthropic response into standard format."""
        content = ""
        tool_calls: list[dict[str, Any]] = []

        for block in data.get("content", []):
            if block["type"] == "text":
                content += block["text"]
            elif block["type"] == "tool_use":
                tool_calls.append(
                    {
                        "id": block["id"],
                        "type": "function",
                        "function": {
                            "name": block["name"],
                            "arguments": block["input"],
                        },
                    }
                )

        usage = data.get("usage", {})
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)

        return {
            "content": content,
            "tool_calls": tool_calls,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
            "model": self.model_name,
        }

    def close(self) -> None:
        """Close the HTTP client."""
        if hasattr(self, "_client") and self._client is not None:
            self._client.close()

    def __del__(self) -> None:
        self.close()


class LLMClientConfig(BaseModel):
    """Configuration for LLM clients."""

    model_config = ConfigDict(extra="forbid")

    provider: str  # "ollama" or "anthropic"
    model: str
    base_url: str | None = None
    api_key: str | None = None
    timeout: float = 120.0


def create_llm_client(config: LLMClientConfig) -> LLMClient:
    """Factory function to create LLM client from config."""
    if config.provider == "ollama":
        return OllamaClient(
            model=config.model,
            base_url=config.base_url or "http://localhost:11434",
            timeout=config.timeout,
        )
    elif config.provider == "anthropic":
        return AnthropicClient(
            model=config.model,
            api_key=config.api_key,
            base_url=config.base_url or "https://api.anthropic.com",
            timeout=config.timeout,
        )
    else:
        raise ValueError(f"Unknown provider: {config.provider}")
