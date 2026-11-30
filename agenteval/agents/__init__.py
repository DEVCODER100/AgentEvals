"""Agent interfaces and implementations.

This module provides:
- Agent: Abstract base class for all agents
- MockAgent: Deterministic agent for testing
- ReActAgent: Reason-Act agent using an LLM client
- LLM clients: OllamaClient, AnthropicClient
- External agents: CLIExternalAgent, HTTPExternalAgent
"""

from agenteval.agents.external import (
    CLIExternalAgent,
    ExternalAgentConfig,
    HTTPExternalAgent,
    create_external_agent,
)
from agenteval.agents.llm_clients import (
    AnthropicClient,
    LLMClientConfig,
    OllamaClient,
    create_llm_client,
)
from agenteval.agents.mock import MockAgent, create_mock_agent
from agenteval.agents.models import Agent, AgentSandbox, AgentToolError, LLMClient
from agenteval.agents.react import ReActAgent

__all__ = [
    # Base
    "Agent",
    "AgentSandbox",
    "AgentToolError",
    # Mock
    "MockAgent",
    "create_mock_agent",
    # ReAct
    "ReActAgent",
    # LLM Clients
    "LLMClient",
    "OllamaClient",
    "AnthropicClient",
    "LLMClientConfig",
    "create_llm_client",
    # External
    "CLIExternalAgent",
    "HTTPExternalAgent",
    "ExternalAgentConfig",
    "create_external_agent",
]
