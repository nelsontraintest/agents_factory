"""Unit tests for MemoryStore SQLite session history and cross-session memories."""

from pathlib import Path

from app.memory_store import MemoryStore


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
