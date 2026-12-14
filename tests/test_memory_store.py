"""Unit tests for MemoryStore SQLite session history, state, and memories."""

from pathlib import Path
import sqlite3

from app.memory_store import MemoryStore


def test_save_state_replaces_state_per_session(tmp_path: Path) -> None:
    """Each session keeps its own state; saving again overwrites it."""
    store = MemoryStore(tmp_path / "test.db")
    assert store.get_state("bot_a", "sess-1") == {}

    store.save_state("bot_a", "sess-1", {"cart": ["tea"]})
    store.save_state("bot_a", "sess-1", {"cart": ["tea", "mochi"]})
    store.save_state("bot_a", "sess-2", {"cart": []})

    assert store.get_state("bot_a", "sess-1") == {"cart": ["tea", "mochi"]}
    assert store.get_state("bot_a", "sess-2") == {"cart": []}


def test_transcript_returns_traces_and_cards_but_history_does_not(
    tmp_path: Path,
) -> None:
    """The UI transcript carries traces and cards; LLM history stays role/content."""
    store = MemoryStore(tmp_path / "test.db")
    trace = {
        "tool_name": "lookup",
        "arguments": {},
        "result": 1,
        "duration_ms": 3,
        "succeeded": True,
    }
    card = {"title": "Tea"}
    store.add_message("bot_a", "sess-1", "user", "Tea?")
    store.add_message("bot_a", "sess-1", "assistant", "Tea!", [trace], [card])

    assert store.get_transcript("bot_a", "sess-1") == [
        {"role": "user", "content": "Tea?", "traces": [], "cards": []},
        {"role": "assistant", "content": "Tea!", "traces": [trace], "cards": [card]},
    ]
    assert store.get_recent_messages("bot_a", "sess-1", limit=5) == [
        {"role": "user", "content": "Tea?"},
        {"role": "assistant", "content": "Tea!"},
    ]


def test_opening_an_old_database_adds_trace_and_card_columns(tmp_path: Path) -> None:
    """An old database keeps its messages and gains the traces/cards columns."""
    database_file = tmp_path / "old.db"
    with sqlite3.connect(database_file) as connection:
        connection.execute(
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "INSERT INTO messages (agent_id, session_id, role, content, created_at)"
            " VALUES ('bot_a', 'sess-1', 'user', 'Old hello', '2026-01-01')"
        )

    store = MemoryStore(database_file)
    store.add_message("bot_a", "sess-1", "assistant", "New reply", [], [{"title": "T"}])

    assert store.get_transcript("bot_a", "sess-1") == [
        {"role": "user", "content": "Old hello", "traces": [], "cards": []},
        {
            "role": "assistant",
            "content": "New reply",
            "traces": [],
            "cards": [{"title": "T"}],
        },
    ]


def test_add_and_read_messages_preserves_order(tmp_path: Path) -> None:
    """Recent session messages come back oldest first up to the limit."""
    store = MemoryStore(tmp_path / "test.db")
    store.add_message("bot_a", "sess-1", "user", "Hi")
    store.add_message("bot_a", "sess-1", "assistant", "Hello!")
    store.add_message("bot_a", "sess-1", "user", "How are you?")

    recent = store.get_recent_messages("bot_a", "sess-1", limit=2)
    assert recent == [
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "How are you?"},
    ]


def test_add_memory_deduplicates_and_deletes(tmp_path: Path) -> None:
    """Duplicate facts are stored once and can be deleted by ID."""
    store = MemoryStore(tmp_path / "test.db")
    store.add_memory("bot_a", "Likes spicy ramen")
    store.add_memory("bot_a", "Likes spicy ramen")

    memories = store.list_memories("bot_a")
    assert len(memories) == 1
    assert memories[0]["fact"] == "Likes spicy ramen"

    deleted = store.delete_memory(int(memories[0]["id"]))
    assert deleted is True
    assert store.list_memories("bot_a") == []
