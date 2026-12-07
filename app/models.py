"""Plain data containers shared across the Agent Factory engine."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class AgentSpec:
    """All settings and tools loaded for a single agent folder."""

    agent_id: str
    name: str
    description: str
    model: str
    system_prompt: str
    memory_enabled: bool
    example_prompts: list[str]
    folder: Path
    tools: list[Callable[..., Any]] = field(default_factory=list)


@dataclass
class ToolCallTrace:
    """One recorded tool call, shown in the Playground Traces panel."""

    tool_name: str
    arguments: dict[str, Any]
    result: Any
    duration_ms: int
    succeeded: bool


@dataclass
class TurnResult:
    """Everything produced by one user message to an agent."""

    session_id: str
    reply: str
    traces: list[ToolCallTrace]
    cards: list[dict[str, Any]]
    model_used: str


@dataclass
class FactoryServices:
    """Bundle the shared engine objects passed into PlaygroundServer."""

    loader: Any
    runner: Any
    memory_store: Any
    ollama_client: Any
