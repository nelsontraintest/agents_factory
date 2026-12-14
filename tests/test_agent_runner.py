"""Unit tests for AgentRunner tool loop, traces, cards, state, and memory injection."""

from pathlib import Path
from typing import Any

from app.agent_runner import AgentRunner
from app.artifact_store import ArtifactStore
from app.memory_store import MemoryStore
from app.models import AgentSpec, ToolContext
from app.upload_store import UploadStore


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


def count_visits(tool_context: ToolContext) -> dict[str, int]:
    """Count how many times this session has called the tool."""
    tool_context.state["visits"] = tool_context.state.get("visits", 0) + 1
    return {"visits": tool_context.state["visits"]}


def save_receipt(item: str, tool_context: ToolContext) -> dict[str, Any]:
    """Save a receipt file for the item as a session artifact."""
    return tool_context.save_artifact("receipt.txt", f"Bought {item}")


def _tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Build a fake assistant message that asks for one tool call."""
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
    }


def _make_agent(tmp_path: Path, builtin_tools: list[str] | None = None) -> AgentSpec:
    """Create a small in-memory AgentSpec for tests."""
    return AgentSpec(
        agent_id="shop_bot",
        name="Shop Bot",
        description="Checks item prices.",
        model="gemma4:latest",
        system_prompt="You help check item prices.",
        builtin_tools=builtin_tools or [],
        example_prompts=[],
        folder=tmp_path,
        tools=[lookup_price, count_visits, save_receipt],
    )


def _make_runner(
    tmp_path: Path,
    fake_ollama: FakeOllamaClient,
) -> tuple[AgentRunner, MemoryStore, ArtifactStore]:
    """Create a runner backed by a temp SQLite file and a temp artifacts folder."""
    store = MemoryStore(tmp_path / "factory.db")
    artifacts = ArtifactStore(tmp_path / "artifacts", "/artifacts")
    runner = AgentRunner(
        ollama_client=fake_ollama,
        memory_store=store,
        artifact_store=artifacts,
        upload_store=UploadStore(tmp_path / "uploads", 1000, [".csv"]),
        max_tool_steps=4,
        max_history_messages=10,
    )
    return runner, store, artifacts


def test_run_turn_executes_tool_and_extracts_card(tmp_path: Path) -> None:
    """AgentRunner runs a requested tool, records a trace, and collects UI cards."""
    fake_ollama = FakeOllamaClient(
        [
            _tool_call("lookup_price", {"item": "Matcha"}),
            {"role": "assistant", "content": "Matcha costs $12."},
        ]
    )
    runner, _, _ = _make_runner(tmp_path, fake_ollama)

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
    runner, store, _ = _make_runner(tmp_path, fake_ollama)
    store.add_memory("shop_bot", "Loves green tea")

    agent = _make_agent(tmp_path, builtin_tools=["memory"])
    runner.run_turn(agent, "brand-new-session", "Recommend a drink")

    system_prompt_sent = fake_ollama.received_messages[0][0]["content"]
    assert "Loves green tea" in system_prompt_sent


def test_run_turn_keeps_state_and_saves_traces_with_the_reply(tmp_path: Path) -> None:
    """Session state carries into the next turn; traces and cards persist per reply."""
    fake_ollama = FakeOllamaClient(
        [
            _tool_call("count_visits", {}),
            {"role": "assistant", "content": "First visit."},
            _tool_call("lookup_price", {"item": "Mochi"}),
            {"role": "assistant", "content": "Mochi costs $12."},
            _tool_call("count_visits", {}),
            {"role": "assistant", "content": "Second visit."},
        ]
    )
    runner, store, _ = _make_runner(tmp_path, fake_ollama)
    agent = _make_agent(tmp_path)

    runner.run_turn(agent, "sess-1", "Count me")
    runner.run_turn(agent, "sess-1", "Price of Mochi?")
    third = runner.run_turn(agent, "sess-1", "Count me again")

    assert third.traces[0].result == {"visits": 2}
    assert store.get_state("shop_bot", "sess-1") == {"visits": 2}
    transcript = store.get_transcript("shop_bot", "sess-1")
    assert [message["role"] for message in transcript] == ["user", "assistant"] * 3
    price_reply = transcript[3]
    assert price_reply["content"] == "Mochi costs $12."
    assert price_reply["traces"][0]["tool_name"] == "lookup_price"
    assert price_reply["traces"][0]["arguments"] == {"item": "Mochi"}
    assert price_reply["cards"] == [{"title": "Mochi", "fields": {"Price": "$12"}}]
    assert transcript[2]["traces"] == []


def test_run_turn_lets_tools_save_session_artifacts(tmp_path: Path) -> None:
    """A tool's save_artifact call writes a file listed under the turn's session."""
    fake_ollama = FakeOllamaClient(
        [
            _tool_call("save_receipt", {"item": "Matcha"}),
            {"role": "assistant", "content": "Receipt saved."},
        ]
    )
    runner, _, artifacts = _make_runner(tmp_path, fake_ollama)

    runner.run_turn(_make_agent(tmp_path), "sess-9", "Save my receipt")

    assert artifacts.list_files("shop_bot", "sess-9") == [
        {
            "filename": "receipt.txt",
            "url": "/artifacts/shop_bot/sess-9/receipt.txt",
            "size_bytes": len("Bought Matcha"),
        }
    ]
    saved = tmp_path / "artifacts" / "shop_bot" / "sess-9" / "receipt.txt"
    assert saved.read_text(encoding="utf-8") == "Bought Matcha"
