"""SQLite library for Banyan Tree episode transcripts and FTS5 search."""

from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3
from typing import Any


class BanyanLibrary:
    """Persist episodes and searchable transcript chunks in a local SQLite file."""

    def __init__(self, database_file: Path) -> None:
        """Create the database folder/tables the first time the library is opened."""
        self._database_file = database_file
        self._database_file.parent.mkdir(parents=True, exist_ok=True)
        self._create_tables()

    def has_episode(self, video_id: str) -> bool:
        """Return True if this YouTube video is already stored."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM episodes WHERE video_id = ?",
                (video_id,),
            ).fetchone()
        return row is not None

    def list_video_ids(self) -> set[str]:
        """Return every video_id already stored in the library."""
        with self._connect() as connection:
            rows = connection.execute("SELECT video_id FROM episodes").fetchall()
        return {row[0] for row in rows}

    def add_episode(
        self,
        video_id: str,
        title: str,
        url: str,
        published_at: str,
        duration_seconds: int,
        transcript: str,
        chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Insert one episode and its chunks, replacing any previous copy."""
        synced_at = self._now_iso()
        with self._connect() as connection:
            # Replace keeps re-syncs idempotent if captions improve later.
            connection.execute("DELETE FROM chunks WHERE video_id = ?", (video_id,))
            connection.execute("DELETE FROM episodes WHERE video_id = ?", (video_id,))
            connection.execute(
                """
                INSERT INTO episodes (
                    video_id, title, url, published_at, duration_seconds,
                    transcript, synced_at, chunk_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video_id,
                    title,
                    url,
                    published_at,
                    duration_seconds,
                    transcript,
                    synced_at,
                    len(chunks),
                ),
            )
            for index, chunk in enumerate(chunks):
                connection.execute(
                    """
                    INSERT INTO chunks (
                        video_id, chunk_index, start_seconds, text
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (
                        video_id,
                        index,
                        int(chunk.get("start_seconds") or 0),
                        str(chunk["text"]),
                    ),
                )
        return {
            "video_id": video_id,
            "title": title,
            "chunk_count": len(chunks),
            "synced_at": synced_at,
        }

    def record_sync_run(self, added_count: int, notes: str) -> None:
        """Save a summary row for a full sync pass."""
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO sync_runs (ran_at, added_count, notes)
                VALUES (?, ?, ?)
                """,
                (self._now_iso(), added_count, notes),
            )

    def search(
        self,
        query: str,
        limit: int,
        snippet_chars: int,
    ) -> list[dict[str, Any]]:
        """Full-text search transcript chunks and return cited snippets."""
        clean_query = query.strip()
        if not clean_query:
            return []

        # Try precise AND first; fall back to OR if nothing matches.
        and_query = self._to_fts_query(clean_query, require_all=True)
        rows = self._run_fts(and_query, limit)
        if not rows:
            or_query = self._to_fts_query(clean_query, require_all=False)
            rows = self._run_fts(or_query, limit)

        hits: list[dict[str, Any]] = []
        for row in rows:
            quote = self._clip(row[5], snippet_chars)
            hits.append(
                {
                    "video_id": row[0],
                    "title": row[1],
                    "url": row[2],
                    "published_at": row[3],
                    "start_seconds": row[4],
                    "quote": quote,
                    "score": float(row[6]),
                }
            )
        return hits

    def _run_fts(self, fts_query: str, limit: int) -> list[tuple]:
        """Execute one FTS5 MATCH query and return raw result rows."""
        with self._connect() as connection:
            return connection.execute(
                """
                SELECT
                    c.video_id,
                    e.title,
                    e.url,
                    e.published_at,
                    c.start_seconds,
                    c.text,
                    bm25(chunks_fts) AS score
                FROM chunks_fts
                JOIN chunks c ON c.id = chunks_fts.rowid
                JOIN episodes e ON e.video_id = c.video_id
                WHERE chunks_fts MATCH ?
                ORDER BY score
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()

    def get_episode(self, video_id: str, preview_chars: int = 900) -> dict[str, Any] | None:
        """Return one episode's metadata and a short transcript preview."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT video_id, title, url, published_at, duration_seconds,
                       transcript, synced_at, chunk_count
                FROM episodes
                WHERE video_id = ?
                """,
                (video_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "video_id": row[0],
            "title": row[1],
            "url": row[2],
            "published_at": row[3],
            "duration_seconds": row[4],
            "transcript_preview": self._clip(row[5], preview_chars),
            "synced_at": row[6],
            "chunk_count": row[7],
        }

    def stats(self) -> dict[str, Any]:
        """Return library counts and the most recent sync timestamp."""
        with self._connect() as connection:
            episode_count = connection.execute(
                "SELECT COUNT(*) FROM episodes"
            ).fetchone()[0]
            chunk_count = connection.execute(
                "SELECT COUNT(*) FROM chunks"
            ).fetchone()[0]
            last_sync = connection.execute(
                "SELECT ran_at, added_count, notes FROM sync_runs ORDER BY id DESC LIMIT 1"
            ).fetchone()
            recent = connection.execute(
                """
                SELECT title, published_at, video_id
                FROM episodes
                ORDER BY published_at DESC, synced_at DESC
                LIMIT 5
                """
            ).fetchall()

        return {
            "episode_count": episode_count,
            "chunk_count": chunk_count,
            "last_sync": (
                {
                    "ran_at": last_sync[0],
                    "added_count": last_sync[1],
                    "notes": last_sync[2],
                }
                if last_sync
                else None
            ),
            "recent_episodes": [
                {"title": row[0], "published_at": row[1], "video_id": row[2]}
                for row in recent
            ],
        }

    def _create_tables(self) -> None:
        """Create episodes, chunks, FTS index, and sync history tables."""
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    video_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    url TEXT NOT NULL,
                    published_at TEXT NOT NULL,
                    duration_seconds INTEGER NOT NULL,
                    transcript TEXT NOT NULL,
                    synced_at TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    start_seconds INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    FOREIGN KEY(video_id) REFERENCES episodes(video_id)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS sync_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ran_at TEXT NOT NULL,
                    added_count INTEGER NOT NULL,
                    notes TEXT NOT NULL
                )
                """
            )
            # FTS5 index over chunk text; content sync keeps deletes consistent.
            connection.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
                USING fts5(
                    text,
                    content='chunks',
                    content_rowid='id'
                )
                """
            )
            connection.execute(
                """
                CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
                END
                """
            )
            connection.execute(
                """
                CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, text)
                    VALUES('delete', old.id, old.text);
                END
                """
            )

    def _connect(self) -> sqlite3.Connection:
        """Open a SQLite connection with foreign keys enabled."""
        connection = sqlite3.connect(self._database_file)
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _to_fts_query(self, query: str, require_all: bool) -> str:
        """Turn free text into a safe FTS5 AND/OR query over meaningful tokens."""
        normalized = (
            query.replace("centre", "center")
            .replace("Centre", "Center")
            .replace("centres", "centers")
        )
        tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]{1,}", normalized)
        if not tokens:
            return '"empty"'
        quoted = [f'"{token}"' for token in tokens[:12]]
        if len(quoted) == 1 or not require_all:
            return " OR ".join(quoted)
        return " AND ".join(quoted)

    def _clip(self, text: str, max_chars: int) -> str:
        """Shorten long text with an ellipsis for agent-friendly snippets."""
        clean = re.sub(r"\s+", " ", text).strip()
        if len(clean) <= max_chars:
            return clean
        return clean[: max_chars - 1].rstrip() + "…"

    def _now_iso(self) -> str:
        """Return the current UTC timestamp in ISO-8601 format."""
        return datetime.now(timezone.utc).isoformat()
