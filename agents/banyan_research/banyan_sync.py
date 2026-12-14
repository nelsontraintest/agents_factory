"""Fetch YouTube playlist metadata and English auto-captions for Banyan Tree."""

import json
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from agents.banyan_research.banyan_library import BanyanLibrary


class BanyanSyncService:
    """Discover new playlist videos, download captions, chunk, and store them."""

    def __init__(
        self,
        library: BanyanLibrary,
        playlist_url: str,
        max_playlist_scan: int,
        caption_lang: str,
        request_pause_seconds: float,
        target_chars: int,
        overlap_chars: int,
    ) -> None:
        """Store sync settings used by every playlist scan."""
        self._library = library
        self._playlist_url = playlist_url
        self._max_playlist_scan = max_playlist_scan
        self._caption_lang = caption_lang
        self._request_pause_seconds = request_pause_seconds
        self._target_chars = target_chars
        self._overlap_chars = overlap_chars

    def sync_new_episodes(self, max_new: int) -> dict[str, Any]:
        """Scan recent playlist entries and ingest up to max_new unseen videos."""
        playlist = self.list_playlist_entries()
        known_ids = self._library.list_video_ids()
        candidates = [item for item in playlist if item["video_id"] not in known_ids]

        added: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        for item in candidates[:max_new]:
            try:
                saved = self.ingest_video(item["video_id"])
                added.append(saved)
            except Exception as error:
                errors.append(
                    {
                        "video_id": item["video_id"],
                        "title": item.get("title", ""),
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
            # Pause between downloads so YouTube is less likely to rate-limit us.
            time.sleep(self._request_pause_seconds)

        notes = f"Scanned {len(playlist)} recent items; {len(candidates)} were new."
        self._library.record_sync_run(added_count=len(added), notes=notes)
        return {
            "scanned": len(playlist),
            "already_saved": len(playlist) - len(candidates),
            "candidates": len(candidates),
            "added_count": len(added),
            "added": added,
            "errors": errors,
            "notes": notes,
        }

    def list_playlist_entries(self) -> list[dict[str, str]]:
        """Return recent playlist videos newest-first using yt-dlp flat mode."""
        command = [
            "yt-dlp",
            "--flat-playlist",
            "--playlist-end",
            str(self._max_playlist_scan),
            "--print",
            "%(id)s\t%(title)s\t%(url)s",
            "--no-warnings",
            "--no-update",
            self._playlist_url,
        ]
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
        entries: list[dict[str, str]] = []
        for line in result.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            video_id = parts[0].strip()
            title = parts[1].strip()
            url = parts[2].strip() if len(parts) > 2 else (
                f"https://www.youtube.com/watch?v={video_id}"
            )
            entries.append({"video_id": video_id, "title": title, "url": url})
        return entries

    def ingest_video(self, video_id: str) -> dict[str, Any]:
        """Download one video's captions, chunk the text, and save to SQLite."""
        meta = self.fetch_video_metadata(video_id)
        caption_events = self.fetch_caption_events(meta)
        transcript, chunks = self.build_chunks(caption_events)
        if not transcript.strip():
            raise RuntimeError(f"No usable caption text for video {video_id}")

        return self._library.add_episode(
            video_id=video_id,
            title=str(meta.get("title") or video_id),
            url=f"https://www.youtube.com/watch?v={video_id}",
            published_at=str(meta.get("upload_date") or meta.get("release_date") or ""),
            duration_seconds=int(meta.get("duration") or 0),
            transcript=transcript,
            chunks=chunks,
        )

    def fetch_video_metadata(self, video_id: str) -> dict[str, Any]:
        """Load yt-dlp JSON metadata for one YouTube video."""
        command = [
            "yt-dlp",
            "--skip-download",
            "--dump-json",
            "--no-warnings",
            "--no-update",
            f"https://www.youtube.com/watch?v={video_id}",
        ]
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(result.stdout)

    def fetch_caption_events(self, meta: dict[str, Any]) -> list[dict[str, Any]]:
        """Download auto-caption JSON events (prefer original English)."""
        auto = meta.get("automatic_captions") or {}
        manual = meta.get("subtitles") or {}
        # Prefer original English auto-captions, then plain English, then manuals.
        for source in (auto, manual):
            for lang in (f"{self._caption_lang}-orig", self._caption_lang):
                tracks = source.get(lang) or []
                url = self._pick_caption_url(tracks)
                if url:
                    return self._download_json3_events(url)
        raise RuntimeError("No English captions available for this video.")

    def build_chunks(
        self,
        events: list[dict[str, Any]],
    ) -> tuple[str, list[dict[str, Any]]]:
        """Turn caption events into a full transcript and overlapping text chunks."""
        segments = self._events_to_segments(events)
        full_text = " ".join(segment["text"] for segment in segments).strip()
        chunks = self._segment_chunks(segments)
        return full_text, chunks

    def _pick_caption_url(self, tracks: list[dict[str, Any]]) -> str | None:
        """Prefer json3 caption tracks, then fall back to the first URL."""
        for preferred in ("json3", "srv3", "vtt"):
            for track in tracks:
                if track.get("ext") == preferred and track.get("url"):
                    return str(track["url"])
        for track in tracks:
            if track.get("url"):
                return str(track["url"])
        return None

    def _download_json3_events(self, url: str) -> list[dict[str, Any]]:
        """Fetch a YouTube timedtext JSON3 payload and return its events list."""
        request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
        events = payload.get("events") or []
        if not isinstance(events, list):
            raise RuntimeError("Caption payload did not contain an events list.")
        return events

    def _events_to_segments(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Flatten caption events into timed text segments."""
        segments: list[dict[str, Any]] = []
        for event in events:
            segs = event.get("segs") or []
            text = "".join(part.get("utf8", "") for part in segs)
            text = text.replace("\n", " ").strip()
            if not text:
                continue
            start_ms = int(event.get("tStartMs") or 0)
            segments.append(
                {
                    "start_seconds": start_ms // 1000,
                    "text": text,
                }
            )
        return segments

    def _segment_chunks(self, segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Pack timed segments into overlapping chunks near the target size."""
        if not segments:
            return []

        chunks: list[dict[str, Any]] = []
        current_parts: list[str] = []
        current_start = segments[0]["start_seconds"]
        current_len = 0

        for segment in segments:
            piece = segment["text"]
            piece_len = len(piece) + 1
            # Start a new chunk once the target size is reached.
            if current_parts and current_len + piece_len > self._target_chars:
                chunks.append(
                    {
                        "start_seconds": current_start,
                        "text": " ".join(current_parts).strip(),
                    }
                )
                overlap = self._overlap_text(" ".join(current_parts))
                current_parts = [overlap, piece] if overlap else [piece]
                current_start = segment["start_seconds"]
                current_len = len(" ".join(current_parts))
            else:
                if not current_parts:
                    current_start = segment["start_seconds"]
                current_parts.append(piece)
                current_len += piece_len

        if current_parts:
            chunks.append(
                {
                    "start_seconds": current_start,
                    "text": " ".join(current_parts).strip(),
                }
            )
        return chunks

    def _overlap_text(self, text: str) -> str:
        """Keep the tail of the previous chunk as overlap for the next chunk."""
        clean = " ".join(text.split())
        if len(clean) <= self._overlap_chars:
            return clean
        return clean[-self._overlap_chars :].strip()
