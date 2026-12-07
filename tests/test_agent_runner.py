"""Unit tests for AgentRunner tool loop, traces, cards, and memory injection."""

from pathlib import Path
from typing import Any

from app.agent_runner import AgentRunner
from app.memory_store import MemoryStore
from app.models import AgentSpec


class FakeOllamaClient:
    """Return scripted Ollama responses so tests run offline in milliseconds."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        """Store scripted assistant messages to pop in order."""
        self._responses = list(responses)
        self.received_messages: list[list[dict[str, Any]]] = []

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Record the prompt sent to the model and return the next fake reply."""
        self.received_messages.append(list(messages))
        return self._responses.pop(0)


def lookup_price(item: str) -> dict[str, Any]:
    """Return a fake item price plus a Playground UI card."""
    return {
        "item": item,
        "price_usd": 12,
        "card": {"title": item, "fields": {"Price": "$12"}},
    }


def _make_agent(tmp_path: Path, memory_enabled: bool = True) -> AgentSpec:
    """Create a small in-memory AgentSpec for tests."""
    return AgentSpec(
        agent_id="shop_bot",
        name="Shop Bot",
        description="Checks item prices.",
        model="gemma4:latest",
        system_prompt="You help check item prices.",
        memory_enabled=memory_enabled,
        example_prompts=[],
        folder=tmp_path,
        tools=[lookup_price],
    )


def test_run_turn_executes_tool_and_extracts_card(tmp_path: Path) -> None:
    """AgentRunner runs a requested tool, records a trace, and collects UI cards."""
    fake_ollama = FakeOllamaClient(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "lookup_price",
                            "arguments": {"item": "Matcha"},
                        }
                    }
                ],
            },
            {"role": "assistant", "content": "Matcha costs $12."},
        ]
    )
    store = MemoryStore(tmp_path / "factory.db")
    runner = AgentRunner(
        ollama_client=fake_ollama,
        memory_store=store,
        max_tool_steps=4,
        max_history_messages=10,
    )

    result = runner.run_turn(_make_agent(tmp_path), "sess-1", "Price of Matcha?")

    assert result.reply == "Matcha costs $12."
    assert len(result.traces) == 1
    assert result.traces[0].tool_name == "lookup_price"
    assert result.traces[0].succeeded is True
    assert result.cards == [{"title": "Matcha", "fields": {"Price": "$12"}}]


def test_run_turn_injects_saved_memories_into_system_prompt(tmp_path: Path) -> None:
    """Memories saved in one session appear in the system prompt of a new session."""
    fake_ollama = FakeOllamaClient(
        [{"role": "assistant", "content": "I see you love tea!"}]
    )
    store = MemoryStore(tmp_path / "factory.db")
    store.add_memory("shop_bot", "Loves green tea")
    runner = AgentRunner(
        ollama_client=fake_ollama,
        memory_store=store,
        max_tool_steps=4,
        max_history_messages=10,
    )

    runner.run_turn(_make_agent(tmp_path), "brand-new-session", "Recommend a drink")

    system_prompt_sent = fake_ollama.received_messages[0][0]["content"]
    assert "Loves green tea" in system_prompt_sent
