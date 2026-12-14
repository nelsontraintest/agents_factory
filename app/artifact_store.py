"""Save files that tools produce, one folder per agent session, served by URL."""

from pathlib import Path
from typing import Any
from urllib.parse import quote


class ArtifactStore:
    """Write and list per-session artifact files under one root folder."""

    def __init__(self, root_folder: Path, url_prefix: str) -> None:
        """Create the root folder so the Playground can serve it right away."""
        self.root_folder = root_folder
        self.url_prefix = url_prefix.rstrip("/")
        self.root_folder.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        agent_id: str,
        session_id: str,
        filename: str,
        data: bytes | str,
    ) -> dict[str, Any]:
        """Write one file into the session folder and return its name, URL, and size."""
        # Keep only the bare file name so a tool cannot write outside its folder.
        clean_name = Path(filename).name
        if clean_name in ("", ".."):
            raise ValueError(f"Artifact filename must name a file, got '{filename}'.")

        folder = self.root_folder / agent_id / session_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / clean_name
        if isinstance(data, str):
            path.write_text(data, encoding="utf-8")
        else:
            path.write_bytes(data)
        return self._describe(agent_id, session_id, path)

    def list_files(self, agent_id: str, session_id: str) -> list[dict[str, Any]]:
        """Return every artifact saved in one session, sorted by file name."""
        folder = self.root_folder / agent_id / session_id
        if not folder.exists():
            return []
        paths = sorted(path for path in folder.iterdir() if path.is_file())
        return [self._describe(agent_id, session_id, path) for path in paths]

    def _describe(self, agent_id: str, session_id: str, path: Path) -> dict[str, Any]:
        """Build the filename, URL, and size summary for one artifact file."""
        url = f"{self.url_prefix}/{agent_id}/{session_id}/{quote(path.name)}"
        return {
            "filename": path.name,
            "url": url,
            "size_bytes": path.stat().st_size,
        }
