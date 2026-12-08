"""Plain data containers shared across the Agent Factory engine."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from app.artifact_store import ArtifactStore
from app.upload_store import UploadStore


@dataclass
class AgentSpec:
    """All settings and tools loaded for a single agent folder."""

    agent_id: str
    name: str
    description: str
    model: str
    system_prompt: str
    builtin_tools: list[str]
    example_prompts: list[str]
    folder: Path
    tools: list[Callable[..., Any]] = field(default_factory=list)


@dataclass
class ToolContext:
    """Per-turn handle a tool can request by declaring a `tool_context` parameter."""

    agent_id: str
    session_id: str
    state: dict[str, Any]
    artifacts: ArtifactStore
    uploads: UploadStore

    def save_artifact(self, filename: str, data: bytes | str) -> dict[str, Any]:
        """Save a file for this session and return its filename, url, and size_bytes."""
        return self.artifacts.save(self.agent_id, self.session_id, filename, data)

    @property
    def uploads_folder(self) -> Path:
        """Return the folder of files the user uploaded for this agent (all chats)."""
        return self.uploads.folder_for(self.agent_id)

    def list_uploads(self) -> list[dict[str, Any]]:
        """Return this agent's uploaded files with filename, size_bytes, modified_at."""
        return self.uploads.list_files(self.agent_id)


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
    artifact_store: Any
    upload_store: Any
