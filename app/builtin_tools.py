"""Shared tools an agent switches on by name with `builtin_tools` in agent.yaml."""

from typing import Any, Callable

from app.memory_store import MemoryStore
from app.models import ToolContext

# The builtin whose saved facts are also injected into the system prompt.
MEMORY_BUILTIN = "memory"


class BuiltinTools:
    """Turn builtin names from agent.yaml into ready-to-register tool functions."""

    def __init__(self, memory_store: MemoryStore) -> None:
        """Keep the shared objects the builtin tools need."""
        self._memory_store = memory_store
        # Each builtin name maps to a factory that returns its tool functions.
        self._factories: dict[str, Callable[[], list[Callable[..., Any]]]] = {
            MEMORY_BUILTIN: self._build_memory_tools,
        }

    def build(self, names: list[str]) -> list[Callable[..., Any]]:
        """Return the tool functions for every builtin name, failing on unknown ones."""
        tools: list[Callable[..., Any]] = []
        for name in names:
            if name not in self._factories:
                known = ", ".join(self._factories)
                raise ValueError(
                    f"Unknown builtin tool '{name}'. Choose from: {known}."
                )
            tools.extend(self._factories[name]())
        return tools

    def _build_memory_tools(self) -> list[Callable[..., Any]]:
        """Return tools that save and recall durable user facts across sessions."""
        memory_store = self._memory_store

        def remember_user_fact(fact: str, tool_context: ToolContext) -> dict[str, str]:
            """Save a durable fact or preference about the user for future chats."""
            return memory_store.add_memory(tool_context.agent_id, fact)

        def recall_user_facts(tool_context: ToolContext) -> list[str]:
            """Return all previously remembered facts about the user."""
            items = memory_store.list_memories(tool_context.agent_id)
            return [str(item["fact"]) for item in items]

        return [remember_user_fact, recall_user_facts]
