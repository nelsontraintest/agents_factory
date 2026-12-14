"""Unit tests for Banyan Research agent tool wrappers with a temp database."""

from pathlib import Path

import agents.banyan_research.tools as banyan_tools
from agents.banyan_research.banyan_library import BanyanLibrary


def test_search_and_stats_tools_use_temp_library(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """search_banyan_library and library_stats work against an isolated DB."""
    db_file = tmp_path / "banyan.db"
    library = BanyanLibrary(db_file)
    library.add_episode(
        video_id="abc123",
        title="Inside India diversification",
        url="https://www.youtube.com/watch?v=abc123",
        published_at="20261118",
        duration_seconds=800,
        transcript="Investors look at India as an alternative to AI concentration.",
        chunks=[
            {
                "start_seconds": 12,
                "text": "Investors look at India as an alternative to AI concentration.",
            }
        ],
    )

    def fake_config() -> dict:
        return {
            "playlist": {"url": "https://example.com", "max_playlist_scan": 5},
            "sync": {
                "default_max_new": 2,
                "hard_max_new": 5,
                "caption_lang": "en",
                "request_pause_seconds": 0,
            },
            "chunking": {"target_chars": 700, "overlap_chars": 80},
            "storage": {"database_file": str(db_file)},
            "search": {
                "default_limit": 5,
                "hard_max_limit": 12,
                "snippet_chars": 200,
            },
        }

    monkeypatch.setattr(banyan_tools, "_load_config", fake_config)
    # Force absolute path handling: PROJECT_ROOT / absolute path still works on Path.
    monkeypatch.setattr(
        banyan_tools,
        "_build_library",
        lambda config: BanyanLibrary(Path(config["storage"]["database_file"])),
    )

    stats = banyan_tools.library_stats()
    assert stats["stats"]["episode_count"] == 1

    search = banyan_tools.search_banyan_library("India AI alternative", limit=3)
    assert search["hit_count"] >= 1
    assert "India" in search["hits"][0]["quote"]

    episode = banyan_tools.get_episode("abc123")
    assert episode["status"] == "ok"
    assert episode["episode"]["title"].startswith("Inside India")
