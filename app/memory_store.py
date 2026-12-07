"""Store chat sessions and cross-session user memories in a local SQLite file."""

from datetime import datetime, timezone
from pathlib import Path
import sqlite3


class MemoryStore:
    """Persist chat history and durable user facts per agent using SQLite."""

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
    ) -> None:
        """Save one chat message (user or assistant) into a session."""
        timestamp = self._now_iso()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO messages (agent_id, session_id, role, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (agent_id, session_id, role, content, timestamp),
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
        """Create the messages and memories tables if they do not exist yet."""
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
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
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL,
                    fact TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def _now_iso(self) -> str:
        """Return the current UTC timestamp in ISO-8601 format."""
        return datetime.now(timezone.utc).isoformat()
