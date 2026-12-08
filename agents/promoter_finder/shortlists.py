"""Local SQLite store of the analyst's saved customer shortlists."""

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any


class ShortlistStore:
    """Save, replace, and list named shortlists of customers picked for action."""

    def __init__(self, database_file: Path) -> None:
        """Create the database file and tables on first use."""
        self._database_file = database_file
        self._database_file.parent.mkdir(parents=True, exist_ok=True)
        self._create_tables()

    def save(self, name: str, reason: str, members: list[dict[str, Any]]) -> dict[str, Any]:
        """Save a shortlist, replacing any earlier shortlist with the same name."""
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as connection:
            connection.execute("DELETE FROM shortlist_members WHERE shortlist_name = ?", (name,))
            connection.execute(
                """
                INSERT INTO shortlists (name, reason, created_at) VALUES (?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET reason = excluded.reason, created_at = excluded.created_at
                """,
                (name, reason, created_at),
            )
            connection.executemany(
                """
                INSERT INTO shortlist_members
                    (shortlist_name, position, customer_id, promoter_score, community_id)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (name, position, member["customer_id"], member["promoter_score"], member["community_id"])
                    for position, member in enumerate(members, start=1)
                ],
            )
        return {"name": name, "reason": reason, "created_at": created_at, "count": len(members)}

    def list_all(self) -> list[dict[str, Any]]:
        """Return every shortlist, newest first, with its customer IDs in saved order."""
        with self._connect() as connection:
            lists = connection.execute(
                "SELECT name, reason, created_at FROM shortlists ORDER BY created_at DESC, name"
            ).fetchall()
            members = connection.execute(
                "SELECT shortlist_name, customer_id FROM shortlist_members ORDER BY shortlist_name, position"
            ).fetchall()
        ids_by_name: dict[str, list[str]] = {}
        for row in members:
            ids_by_name.setdefault(row["shortlist_name"], []).append(row["customer_id"])
        return [
            {
                "name": row["name"],
                "reason": row["reason"],
                "created_at": row["created_at"],
                "count": len(ids_by_name.get(row["name"], [])),
                "customer_ids": ids_by_name.get(row["name"], []),
            }
            for row in lists
        ]

    def _create_tables(self) -> None:
        """Create the shortlist tables if they do not exist yet."""
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS shortlists (
                    name TEXT PRIMARY KEY,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS shortlist_members (
                    shortlist_name TEXT NOT NULL REFERENCES shortlists(name),
                    position INTEGER NOT NULL,
                    customer_id TEXT NOT NULL,
                    promoter_score REAL NOT NULL,
                    community_id TEXT NOT NULL,
                    PRIMARY KEY (shortlist_name, position)
                );
                """
            )

    def _connect(self) -> sqlite3.Connection:
        """Open a SQLite connection whose rows read like dicts."""
        connection = sqlite3.connect(self._database_file)
        connection.row_factory = sqlite3.Row
        return connection
