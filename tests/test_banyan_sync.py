"""Unit tests for Banyan caption chunking without hitting the network."""

from agents.banyan_research.banyan_library import BanyanLibrary
from agents.banyan_research.banyan_sync import BanyanSyncService


def _make_service(tmp_path) -> BanyanSyncService:
    """Create a sync service pointed at a temporary SQLite library."""
    library = BanyanLibrary(tmp_path / "banyan.db")
    return BanyanSyncService(
        library=library,
        playlist_url="https://example.com/playlist",
        max_playlist_scan=10,
        caption_lang="en",
        request_pause_seconds=0,
        target_chars=40,
        overlap_chars=10,
    )


def test_build_chunks_from_caption_events(tmp_path) -> None:
    """Caption events become a transcript and multiple overlapping chunks."""
    service = _make_service(tmp_path)
    events = [
        {"tStartMs": 0, "segs": [{"utf8": "Asia data centres need power."}]},
        {"tStartMs": 2000, "segs": [{"utf8": "Chips and cooling matter a lot."}]},
        {"tStartMs": 4000, "segs": [{"utf8": "Investors watch US versus China closely."}]},
        {"tStartMs": 6000, "segs": [{"utf8": "Hong Kong remains a funding hub."}]},
    ]

    transcript, chunks = service.build_chunks(events)
    assert "Asia data centres" in transcript
    assert len(chunks) >= 2
    assert chunks[0]["start_seconds"] == 0
    assert all("text" in chunk for chunk in chunks)


def test_events_to_segments_skips_empty_events(tmp_path) -> None:
    """Empty caption events are ignored while timed text is kept."""
    service = _make_service(tmp_path)
    events = [
        {"tStartMs": 1000, "segs": [{"utf8": "\n"}]},
        {"tStartMs": 2500, "segs": [{"utf8": "Fred welcomes Frank Lee."}]},
    ]
    segments = service._events_to_segments(events)
    assert segments == [{"start_seconds": 2, "text": "Fred welcomes Frank Lee."}]
