"""Discover and load every agent defined in a subfolder under agents/."""

import importlib.util
from pathlib import Path
from typing import Any, Callable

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
    ) -> None:
        """Store folder and filename settings used to discover agents."""
        self._agents_folder = agents_folder
        self._agent_config_name = agent_config_name
        self._tools_file_name = tools_file_name
        self._default_model = default_model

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

    def load_one(self, agent_id: str) -> AgentSpec:
        """Load a single agent by its folder name, or raise KeyError if missing."""
        folder = self._agents_folder / agent_id
        config_file = folder / self._agent_config_name
        if not config_file.exists():
            raise KeyError(f"Agent '{agent_id}' not found in {self._agents_folder}")
        return self._load_folder(folder, config_file)

    def _load_folder(self, folder: Path, config_file: Path) -> AgentSpec:
        """Parse one agent's YAML config and dynamically load its tools.py."""
        raw = load_yaml_file(config_file)
        tools_file = folder / self._tools_file_name
        tools = self._load_tools(folder.name, tools_file) if tools_file.exists() else []

        # Use the agent's chosen model, or fall back to settings.yaml default_model.
        model_name = str(raw.get("model") or self._default_model).strip()
        return AgentSpec(
            agent_id=folder.name,
            name=str(raw["name"]),
            description=str(raw["description"]),
            model=model_name,
            system_prompt=str(raw["system_prompt"]),
            memory_enabled=bool(raw["memory_enabled"]),
            example_prompts=list(raw.get("example_prompts", [])),
            folder=folder,
            tools=tools,
        )

    def _load_tools(
        self,
        agent_id: str,
        tools_file: Path,
    ) -> list[Callable[..., Any]]:
        """Import an agent's tools.py file dynamically and read its TOOLS list."""
        module_name = f"agent_tools_{agent_id}"
        spec = importlib.util.spec_from_file_location(module_name, tools_file)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load tools module: {tools_file}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        tools = getattr(module, "TOOLS", [])
        if not isinstance(tools, list):
            raise TypeError(f"TOOLS in {tools_file} must be a list of functions.")
        return tools
