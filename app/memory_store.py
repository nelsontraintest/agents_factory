"""Store chat sessions, session state, and cross-session memories in SQLite."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

# Columns added to `messages` after the first release, created on old databases.
MESSAGE_EXTRA_COLUMNS = ("traces_json", "cards_json")


class MemoryStore:
    """Persist chat history, session state, and durable user facts per agent."""

    def __init__(self, database_file: Path) -> None:
        """Ensure the database folder exists and create tables on first run."""
        self._database_file = database_file
        self._database_file.parent.mkdir(parents=True, exist_ok=True)
        self._create_tables()

    def add_message(
        self,
        agent_id: str,
        session_id: str,
        role: str,
        content: str,
        traces: list[dict[str, Any]] | None = None,
        cards: list[dict[str, Any]] | None = None,
    ) -> None:
        """Save one chat message, plus the tool traces and cards behind a reply."""
        traces_json = json.dumps(traces, default=str) if traces else None
        cards_json = json.dumps(cards, default=str) if cards else None
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO messages
                    (agent_id, session_id, role, content, created_at,
                     traces_json, cards_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    agent_id,
                    session_id,
                    role,
                    content,
                    self._now_iso(),
                    traces_json,
                    cards_json,
                ),
            )

    def get_recent_messages(
        self,
        agent_id: str,
        session_id: str,
        limit: int,
    ) -> list[dict[str, str]]:
        """Return the most recent messages for a session, oldest first."""
        # Query newest first to apply LIMIT, then reverse so chat reads in order.
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT role, content
                FROM messages
                WHERE agent_id = ? AND session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (agent_id, session_id, limit),
            ).fetchall()

        messages = [{"role": row[0], "content": row[1]} for row in reversed(rows)]
        return messages

    def get_transcript(self, agent_id: str, session_id: str) -> list[dict[str, Any]]:
        """Return every message in a session with its traces and cards, oldest first."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT role, content, traces_json, cards_json
                FROM messages
                WHERE agent_id = ? AND session_id = ?
                ORDER BY id ASC
                """,
                (agent_id, session_id),
            ).fetchall()

        return [
            {
                "role": row[0],
                "content": row[1],
                "traces": json.loads(row[2]) if row[2] else [],
                "cards": json.loads(row[3]) if row[3] else [],
            }
            for row in rows
        ]

    def list_sessions(self, agent_id: str) -> list[dict[str, str]]:
        """Return recent session IDs and their first user message for an agent."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT session_id, MIN(created_at) AS started_at, content
                FROM messages
                WHERE agent_id = ? AND role = 'user'
                GROUP BY session_id
                ORDER BY MAX(id) DESC
                """,
                (agent_id,),
            ).fetchall()

        return [
            {"session_id": row[0], "started_at": row[1], "preview": row[2][:60]}
            for row in rows
        ]

    def get_state(self, agent_id: str, session_id: str) -> dict[str, Any]:
        """Return a session's saved state scratchpad, or an empty dict if none."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT state_json
                FROM session_state
                WHERE agent_id = ? AND session_id = ?
                """,
                (agent_id, session_id),
            ).fetchone()
        return json.loads(row[0]) if row else {}

    def save_state(self, agent_id: str, session_id: str, state: dict[str, Any]) -> None:
        """Replace a session's saved state scratchpad with the given dict."""
        # Upsert: one row per (agent, session), overwritten after every turn.
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO session_state (agent_id, session_id, state_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT (agent_id, session_id) DO UPDATE SET
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (agent_id, session_id, json.dumps(state, default=str), self._now_iso()),
            )

    def add_memory(self, agent_id: str, fact: str) -> dict[str, str]:
        """Store a durable user fact for an agent, skipping exact duplicates."""
        clean_fact = fact.strip()
        if not clean_fact:
            raise ValueError("Memory fact cannot be empty.")

        # Avoid saving the exact same fact twice for the same agent.
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT id FROM memories WHERE agent_id = ? AND fact = ?",
                (agent_id, clean_fact),
            ).fetchone()
            if existing is None:
                connection.execute(
                    """
                    INSERT INTO memories (agent_id, fact, created_at)
                    VALUES (?, ?, ?)
                    """,
                    (agent_id, clean_fact, self._now_iso()),
                )

        return {"status": "saved", "fact": clean_fact}

    def list_memories(self, agent_id: str) -> list[dict[str, str | int]]:
        """Return all saved cross-session facts for an agent."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, fact, created_at
                FROM memories
                WHERE agent_id = ?
                ORDER BY id ASC
                """,
                (agent_id,),
            ).fetchall()

        return [
            {"id": row[0], "fact": row[1], "created_at": row[2]}
            for row in rows
        ]

    def delete_memory(self, memory_id: int) -> bool:
        """Delete one saved memory by ID and return True if a row was removed."""
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM memories WHERE id = ?",
                (memory_id,),
            )
            return cursor.rowcount > 0

    def _connect(self) -> sqlite3.Connection:
        """Open a SQLite connection to the factory database file."""
        return sqlite3.connect(self._database_file)

    def _create_tables(self) -> None:
        """Create the messages, session_state, and memories tables if missing."""
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    traces_json TEXT,
                    cards_json TEXT
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS session_state (
                    agent_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (agent_id, session_id)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL,
                    fact TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._add_missing_message_columns(connection)

    def _add_missing_message_columns(self, connection: sqlite3.Connection) -> None:
        """Add newer `messages` columns to databases created before they existed."""
        rows = connection.execute("PRAGMA table_info(messages)").fetchall()
        existing_columns = {row[1] for row in rows}
        for column in MESSAGE_EXTRA_COLUMNS:
            if column not in existing_columns:
                connection.execute(f"ALTER TABLE messages ADD COLUMN {column} TEXT")

    def _now_iso(self) -> str:
        """Return the current UTC timestamp in ISO-8601 format."""
        return datetime.now(timezone.utc).isoformat()
