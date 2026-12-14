"""Keep files a user uploads for an agent, one folder per agent, shared by its chats."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class UploadStore:
    """Save, list, and delete uploaded data files under one root folder."""

    def __init__(
        self,
        root_folder: Path,
        max_bytes: int,
        allowed_extensions: list[str],
    ) -> None:
        """Keep the root folder plus the size and file-type limits."""
        self.root_folder = root_folder
        self.max_bytes = max_bytes
        self.allowed_extensions = [extension.lower() for extension in allowed_extensions]

    def folder_for(self, agent_id: str) -> Path:
        """Return the agent's upload folder, creating it on first use."""
        folder = self.root_folder / agent_id
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def save(self, agent_id: str, filename: str, data: bytes) -> dict[str, Any]:
        """Write one upload, replacing a same-named file, and return its summary."""
        clean_name = self._clean_name(filename)
        if Path(clean_name).suffix.lower() not in self.allowed_extensions:
            allowed = ", ".join(self.allowed_extensions)
            raise ValueError(f"'{clean_name}' is not an allowed file type ({allowed}).")
        if len(data) > self.max_bytes:
            raise ValueError(
                f"'{clean_name}' is {len(data)} bytes; the limit is {self.max_bytes}."
            )

        path = self.folder_for(agent_id) / clean_name
        path.write_bytes(data)
        return self._describe(path)

    def list_files(self, agent_id: str) -> list[dict[str, Any]]:
        """Return every file uploaded for one agent, sorted by file name."""
        folder = self.root_folder / agent_id
        if not folder.exists():
            return []
        paths = sorted(path for path in folder.iterdir() if path.is_file())
        return [self._describe(path) for path in paths]

    def delete(self, agent_id: str, filename: str) -> bool:
        """Delete one uploaded file and return whether it existed."""
        path = self.root_folder / agent_id / self._clean_name(filename)
        if not path.is_file():
            return False
        path.unlink()
        return True

    def _clean_name(self, filename: str) -> str:
        """Keep only the bare file name so an upload cannot land outside its folder."""
        clean_name = Path(filename).name
        if clean_name in ("", ".", ".."):
            raise ValueError(f"Upload filename must name a file, got '{filename}'.")
        return clean_name

    def _describe(self, path: Path) -> dict[str, Any]:
        """Build the filename, size, and modified time summary for one file."""
        stat = path.stat()
        modified_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
        return {
            "filename": path.name,
            "size_bytes": stat.st_size,
            "modified_at": modified_at.isoformat(timespec="seconds"),
        }
