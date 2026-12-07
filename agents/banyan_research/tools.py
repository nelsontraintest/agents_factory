"""Tools for the Banyan Research Librarian agent."""

from pathlib import Path
from typing import Any

from agents.banyan_research.banyan_library import BanyanLibrary
from agents.banyan_research.banyan_sync import BanyanSyncService
from app.config_loader import PROJECT_ROOT, load_yaml_file

AGENT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = AGENT_DIR / "config.yaml"


def sync_new_episodes(max_new: int = 8) -> dict[str, Any]:
    """Download new Under the Banyan Tree YouTube captions into the local library."""
    config = _load_config()
    hard_max = int(config["sync"]["hard_max_new"])
    requested = max(1, min(int(max_new), hard_max))
    service = _build_sync_service(config)
    result = service.sync_new_episodes(requested)
    stats = _build_library(config).stats()
    return {
        "status": "ok",
        "requested_max_new": requested,
        "sync": result,
        "library": {
            "episode_count": stats["episode_count"],
            "chunk_count": stats["chunk_count"],
        },
        "card": {
            "title": "Banyan library sync",
            "subtitle": result["notes"],
            "fields": {
                "Added": str(result["added_count"]),
                "Errors": str(len(result["errors"])),
                "Episodes in library": str(stats["episode_count"]),
            },
        },
    }


def search_banyan_library(query: str, limit: int = 5) -> dict[str, Any]:
    """Search local Banyan Tree transcripts and return cited quote snippets."""
    clean_query = query.strip()
    if not clean_query:
        return {"error": "Please provide a search query."}

    config = _load_config()
    hard_max = int(config["search"]["hard_max_limit"])
    hit_limit = max(1, min(int(limit), hard_max))
    library = _build_library(config)
    hits = library.search(
        query=clean_query,
        limit=hit_limit,
        snippet_chars=int(config["search"]["snippet_chars"]),
    )
    return {
        "status": "ok",
        "query": clean_query,
        "hit_count": len(hits),
        "hits": hits,
        "card": {
            "title": f"Search: {clean_query}",
            "subtitle": f"{len(hits)} transcript hit(s)",
            "fields": {
                "Top episode": hits[0]["title"] if hits else "No matches",
                "Library size": str(library.stats()["episode_count"]),
            },
        },
    }


def get_episode(video_id: str) -> dict[str, Any]:
    """Load one saved episode's metadata and a short transcript preview."""
    clean_id = video_id.strip()
    if not clean_id:
        return {"error": "Please provide a YouTube video_id."}

    config = _load_config()
    episode = _build_library(config).get_episode(clean_id)
    if episode is None:
        return {"error": f"Episode '{clean_id}' is not in the local library yet."}
    return {
        "status": "ok",
        "episode": episode,
        "card": {
            "title": episode["title"],
            "subtitle": episode["published_at"] or episode["video_id"],
            "fields": {
                "Chunks": str(episode["chunk_count"]),
                "Duration (sec)": str(episode["duration_seconds"]),
                "URL": episode["url"],
            },
        },
    }


def library_stats() -> dict[str, Any]:
    """Show how many Banyan Tree episodes are indexed and when sync last ran."""
    config = _load_config()
    stats = _build_library(config).stats()
    last_sync = stats["last_sync"] or {"ran_at": "never", "added_count": 0}
    return {
        "status": "ok",
        "stats": stats,
        "card": {
            "title": "Banyan library status",
            "subtitle": f"Last sync: {last_sync.get('ran_at', 'never')}",
            "fields": {
                "Episodes": str(stats["episode_count"]),
                "Chunks": str(stats["chunk_count"]),
                "Recent title": (
                    stats["recent_episodes"][0]["title"]
                    if stats["recent_episodes"]
                    else "None yet"
                ),
            },
        },
    }


def _load_config() -> dict[str, Any]:
    """Read agents/banyan_research/config.yaml."""
    return load_yaml_file(CONFIG_FILE)


def _build_library(config: dict[str, Any]) -> BanyanLibrary:
    """Create the SQLite library using the configured database path."""
    db_path = Path(config["storage"]["database_file"])
    if not db_path.is_absolute():
        db_path = PROJECT_ROOT / db_path
    return BanyanLibrary(db_path)


def _build_sync_service(config: dict[str, Any]) -> BanyanSyncService:
    """Wire the YouTube sync service with library + YAML settings."""
    return BanyanSyncService(
        library=_build_library(config),
        playlist_url=config["playlist"]["url"],
        max_playlist_scan=int(config["playlist"]["max_playlist_scan"]),
        caption_lang=str(config["sync"]["caption_lang"]),
        request_pause_seconds=float(config["sync"]["request_pause_seconds"]),
        target_chars=int(config["chunking"]["target_chars"]),
        overlap_chars=int(config["chunking"]["overlap_chars"]),
    )


# Every function in TOOLS is automatically registered for this agent.
TOOLS = [sync_new_episodes, search_banyan_library, get_episode, library_stats]
