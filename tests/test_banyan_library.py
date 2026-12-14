"""Unit tests for BanyanLibrary SQLite storage and FTS5 search."""

from pathlib import Path

from agents.banyan_research.banyan_library import BanyanLibrary


def _seed_episode(library: BanyanLibrary, video_id: str, title: str, text: str) -> None:
    """Insert one tiny episode with a single searchable chunk."""
    library.add_episode(
        video_id=video_id,
        title=title,
        url=f"https://www.youtube.com/watch?v={video_id}",
        published_at="20260101",
        duration_seconds=600,
        transcript=text,
        chunks=[{"start_seconds": 0, "text": text}],
    )


def test_search_finds_relevant_chunk_and_citation(tmp_path: Path) -> None:
    """FTS search returns the matching quote with episode metadata."""
    library = BanyanLibrary(tmp_path / "banyan.db")
    _seed_episode(
        library,
        "vid1",
        "Data centres in Asia",
        "Frank explains how power and chips shape data centre economics in Asia.",
    )
    _seed_episode(
        library,
        "vid2",
        "India remittances",
        "Herald discusses remittance flows from the Gulf into India.",
    )

    hits = library.search("data centre chips", limit=5, snippet_chars=200)
    assert len(hits) >= 1
    assert hits[0]["video_id"] == "vid1"
    assert "data centre" in hits[0]["quote"].lower() or "chips" in hits[0]["quote"].lower()
    assert hits[0]["url"].endswith("vid1")


def test_add_episode_replace_updates_chunks(tmp_path: Path) -> None:
    """Re-ingesting the same video_id replaces old chunks instead of duplicating."""
    library = BanyanLibrary(tmp_path / "banyan.db")
    _seed_episode(library, "vid1", "Old title", "Old transcript about bananas.")
    library.add_episode(
        video_id="vid1",
        title="New title",
        url="https://www.youtube.com/watch?v=vid1",
        published_at="20260201",
        duration_seconds=700,
        transcript="Updated transcript about semiconductors.",
        chunks=[
            {"start_seconds": 0, "text": "Updated transcript about semiconductors."},
            {"start_seconds": 30, "text": "Second chunk on memory chips."},
        ],
    )

    stats = library.stats()
    assert stats["episode_count"] == 1
    assert stats["chunk_count"] == 2
    episode = library.get_episode("vid1")
    assert episode is not None
    assert episode["title"] == "New title"
    hits = library.search("semiconductors", limit=3, snippet_chars=120)
    assert hits and "semiconductors" in hits[0]["quote"]


def test_stats_tracks_sync_runs(tmp_path: Path) -> None:
    """library.stats reports the latest sync_run notes."""
    library = BanyanLibrary(tmp_path / "banyan.db")
    library.record_sync_run(added_count=2, notes="Added two episodes")
    stats = library.stats()
    assert stats["last_sync"]["added_count"] == 2
    assert "two episodes" in stats["last_sync"]["notes"]
