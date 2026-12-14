"""Create a new agent's files and starter test from templates, never overwriting."""

from dataclasses import dataclass
import json
import keyword
from pathlib import Path
import re
from string import Template

# Agent ids become Python package names and URL parts, so they must be snake_case.
AGENT_ID_PATTERN = re.compile(r"[a-z][a-z0-9_]*")


@dataclass
class ScaffoldResult:
    """Files a scaffold run wrote, and files it left alone because they existed."""

    created: list[Path]
    skipped: list[Path]


class AgentScaffolder:
    """Render each template file into its target path for a new agent id."""

    def __init__(
        self,
        templates_folder: Path,
        target_root: Path,
        files: dict[str, str],
    ) -> None:
        """Store where templates live, the root targets are relative to, and the map."""
        self._templates_folder = templates_folder
        self._target_root = target_root
        self._files = files

    def scaffold(self, agent_id: str, name: str, description: str) -> ScaffoldResult:
        """Write every target file that does not exist yet and report the rest."""
        if not AGENT_ID_PATTERN.fullmatch(agent_id) or keyword.iskeyword(agent_id):
            raise ValueError(
                f"Agent id '{agent_id}' must be snake_case: lowercase letters, digits, "
                "and underscores, starting with a letter (e.g. recipe_helper)."
            )

        # Step 1: Render everything first, so a broken template writes nothing.
        # json.dumps quotes text safely for YAML, which accepts JSON strings.
        values = {
            "agent_id": agent_id,
            "name": name,
            "name_yaml": json.dumps(name, ensure_ascii=False),
            "description_yaml": json.dumps(description, ensure_ascii=False),
        }
        rendered = [
            (self._target_path(target, values), self._render(template_name, values))
            for template_name, target in self._files.items()
        ]

        # Step 2: Create each file only if it is missing ("x" mode refuses to
        # overwrite), so rerunning after edits or a partial run is safe.
        result = ScaffoldResult(created=[], skipped=[])
        for path, text in rendered:
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with open(path, "x", encoding="utf-8") as file:
                    file.write(text)
                result.created.append(path)
            except FileExistsError:
                result.skipped.append(path)
        return result

    def _render(self, template_name: str, values: dict[str, str]) -> str:
        """Fill one template file's $placeholders, failing on any unknown name."""
        template_text = (self._templates_folder / template_name).read_text(
            encoding="utf-8"
        )
        return Template(template_text).substitute(values)

    def _target_path(self, target: str, values: dict[str, str]) -> Path:
        """Turn a target like 'agents/$agent_id/tools.py' into a real path."""
        return self._target_root / Template(target).substitute(values)
