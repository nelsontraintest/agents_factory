"""Discover and load every agent defined in a subfolder under agents/."""

import importlib
import sys
from pathlib import Path
from typing import Any, Callable

from app.builtin_tools import BuiltinTools
from app.config_loader import load_yaml_file
from app.models import AgentSpec


class AgentLoader:
    """Scan the agents directory and turn each valid folder into an AgentSpec."""

    def __init__(
        self,
        agents_folder: Path,
        agent_config_name: str,
        tools_file_name: str,
        default_model: str,
        builtin_tools: BuiltinTools,
    ) -> None:
        """Store folder and filename settings used to discover agents."""
        self._agents_folder = agents_folder
        self._agent_config_name = agent_config_name
        self._tools_file_name = tools_file_name
        self._default_model = default_model
        self._builtin_tools = builtin_tools

        # Agent tools are imported as packages, so the agents folder's parent
        # must be on the import path.
        parent_folder = str(agents_folder.parent)
        if parent_folder not in sys.path:
            sys.path.append(parent_folder)

    def load_all(self) -> dict[str, AgentSpec]:
        """Load every agent subfolder sorted by folder name."""
        if not self._agents_folder.exists():
            return {}

        agents: dict[str, AgentSpec] = {}
        for folder in sorted(self._agents_folder.iterdir()):
            if not folder.is_dir():
                continue
            config_file = folder / self._agent_config_name
            if not config_file.exists():
                continue
            spec = self._load_folder(folder, config_file)
            agents[spec.agent_id] = spec

        return agents

    def has_agent(self, agent_id: str) -> bool:
        """Return whether agents/<agent_id>/ holds an agent config, without importing it."""
        return (self._agents_folder / agent_id / self._agent_config_name).exists()

    def load_one(self, agent_id: str) -> AgentSpec:
        """Load a single agent by its folder name, or raise KeyError if missing."""
        if not self.has_agent(agent_id):
            raise KeyError(f"Agent '{agent_id}' not found in {self._agents_folder}")
        folder = self._agents_folder / agent_id
        return self._load_folder(folder, folder / self._agent_config_name)

    def _load_folder(self, folder: Path, config_file: Path) -> AgentSpec:
        """Parse one agent's YAML config and collect its own plus builtin tools."""
        raw = load_yaml_file(config_file)
        tools_file = folder / self._tools_file_name
        tools = self._load_tools(folder.name) if tools_file.exists() else []

        # Add the shared builtin tools the agent switched on, failing on bad names.
        builtin_names = raw.get("builtin_tools") or []
        if not isinstance(builtin_names, list):
            raise ValueError(
                f"builtin_tools in {config_file} must be a list, e.g. [memory]."
            )
        try:
            tools = tools + self._builtin_tools.build(builtin_names)
        except ValueError as error:
            raise ValueError(f"{config_file}: {error}") from error

        # Use the agent's chosen model, or fall back to settings.yaml default_model.
        model_name = str(raw.get("model") or self._default_model).strip()
        return AgentSpec(
            agent_id=folder.name,
            name=str(raw["name"]),
            description=str(raw["description"]),
            model=model_name,
            system_prompt=str(raw["system_prompt"]),
            builtin_tools=builtin_names,
            example_prompts=list(raw.get("example_prompts", [])),
            folder=folder,
            tools=tools,
        )

    def _load_tools(self, agent_id: str) -> list[Callable[..., Any]]:
        """Import agents.<agent_id>.tools fresh and read its TOOLS list."""
        package_name = f"{self._agents_folder.name}.{agent_id}"
        module_name = f"{package_name}.{Path(self._tools_file_name).stem}"

        # Step 1: Forget this agent's cached modules so Reload picks up edited code.
        submodule_prefix = f"{package_name}."
        for loaded_name in list(sys.modules):
            if loaded_name == package_name or loaded_name.startswith(submodule_prefix):
                del sys.modules[loaded_name]

        # Step 2: Import as a package module so tools.py can import its siblings.
        # invalidate_caches lets a folder created since startup be found.
        importlib.invalidate_caches()
        module = importlib.import_module(module_name)

        tools = getattr(module, "TOOLS", [])
        if not isinstance(tools, list):
            raise TypeError(f"TOOLS in {module_name} must be a list of functions.")
        return tools
