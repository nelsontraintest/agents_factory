"""Unit tests for ArtifactStore per-session file saving and listing."""

from pathlib import Path

import pytest

from app.artifact_store import ArtifactStore


def test_save_and_list_files_per_session(tmp_path: Path) -> None:
    """Saved text and bytes are listed with URL and size for their session only."""
    store = ArtifactStore(tmp_path / "artifacts", "/artifacts/")
    store.save("chart_bot", "sess-1", "notes.txt", "hello")
    store.save("chart_bot", "sess-1", "plot.png", b"\x89PNG")
    store.save("chart_bot", "sess-2", "other.txt", "elsewhere")

    assert store.list_files("chart_bot", "sess-1") == [
        {
            "filename": "notes.txt",
            "url": "/artifacts/chart_bot/sess-1/notes.txt",
            "size_bytes": 5,
        },
        {
            "filename": "plot.png",
            "url": "/artifacts/chart_bot/sess-1/plot.png",
            "size_bytes": 4,
        },
    ]
    assert store.list_files("chart_bot", "never-used") == []


def test_save_keeps_files_inside_the_session_folder(tmp_path: Path) -> None:
    """A filename with folders or '..' is reduced to its bare name."""
    store = ArtifactStore(tmp_path / "artifacts", "/artifacts")

    saved = store.save("chart_bot", "sess-1", "../../escape.txt", "x")

    assert saved["filename"] == "escape.txt"
    assert (tmp_path / "artifacts" / "chart_bot" / "sess-1" / "escape.txt").exists()
    assert not (tmp_path / "escape.txt").exists()


@pytest.mark.parametrize("filename", ["", "..", "reports/.."])
def test_save_rejects_filenames_without_a_file_part(
    tmp_path: Path,
    filename: str,
) -> None:
    """A filename with no file part is refused."""
    store = ArtifactStore(tmp_path / "artifacts", "/artifacts")

    with pytest.raises(ValueError):
        store.save("chart_bot", "sess-1", filename, "x")
