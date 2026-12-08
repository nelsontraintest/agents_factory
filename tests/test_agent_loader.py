"""Unit tests for AgentLoader folder discovery and dynamic tools.py loading."""

from pathlib import Path

import pytest

from app.agent_loader import AgentLoader
from app.builtin_tools import BuiltinTools
from app.config_loader import PROJECT_ROOT
from app.memory_store import MemoryStore
from app.python_sandbox import PythonSandbox

AGENT_YAML = (
    'name: "Demo Bot"\n'
    'description: "Says hello."\n'
    'model: ""\n'
    'system_prompt: "Be helpful."\n'
)

GREET_TOOLS = (
    'def greet(name: str) -> str:\n'
    '    """Greet someone."""\n'
    '    return f"Hi {name}"\n\n'
    'TOOLS = [greet]\n'
)


def _make_loader(agents_folder: Path, tmp_path: Path) -> AgentLoader:
    """Create a loader with the project's standard file names."""
    return AgentLoader(
        agents_folder=agents_folder,
        agent_config_name="agent.yaml",
        tools_file_name="tools.py",
        default_model="gemma4:latest",
        builtin_tools=BuiltinTools(
            MemoryStore(tmp_path / "factory.db"),
            PythonSandbox(tmp_path / "sandbox", 5, 1000, 1_000_000),
        ),
    )


def _write_demo_bot(
    agents_folder: Path,
    tools_source: str,
    extra_yaml: str = "",
) -> None:
    """Create agents_folder/demo_bot with agent.yaml and the given tools.py."""
    agent_dir = agents_folder / "demo_bot"
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "agent.yaml").write_text(AGENT_YAML + extra_yaml, encoding="utf-8")
    (agent_dir / "tools.py").write_text(tools_source, encoding="utf-8")


def test_load_all_discovers_agent_yaml_and_tools(tmp_path: Path) -> None:
    """AgentLoader reads agent.yaml and registers functions from tools.py."""
    agents_folder = tmp_path / "loader_discover_agents"
    _write_demo_bot(agents_folder, GREET_TOOLS)

    loaded = _make_loader(agents_folder, tmp_path).load_all()

    assert list(loaded.keys()) == ["demo_bot"]
    assert loaded["demo_bot"].model == "gemma4:latest"
    assert loaded["demo_bot"].builtin_tools == []
    assert len(loaded["demo_bot"].tools) == 1
    assert loaded["demo_bot"].tools[0]("Alex") == "Hi Alex"


def test_load_one_adds_requested_builtin_tools(tmp_path: Path) -> None:
    """builtin_tools: [memory] adds the memory tools after the agent's own tools."""
    agents_folder = tmp_path / "loader_builtin_agents"
    _write_demo_bot(agents_folder, GREET_TOOLS, "builtin_tools: [memory]\n")

    agent = _make_loader(agents_folder, tmp_path).load_one("demo_bot")

    assert agent.builtin_tools == ["memory"]
    assert [tool.__name__ for tool in agent.tools] == [
        "greet",
        "remember_user_fact",
        "recall_user_facts",
    ]


def test_load_one_rejects_unknown_builtin_tool(tmp_path: Path) -> None:
    """A misspelled builtin name fails at load time instead of being ignored."""
    agents_folder = tmp_path / "loader_unknown_agents"
    _write_demo_bot(agents_folder, GREET_TOOLS, "builtin_tools: [memroy]\n")

    with pytest.raises(ValueError, match="memroy"):
        _make_loader(agents_folder, tmp_path).load_one("demo_bot")


def test_load_one_picks_up_edited_tools_and_sibling_modules(tmp_path: Path) -> None:
    """Reloading an agent runs its edited tools.py, which can import a sibling."""
    agents_folder = tmp_path / "loader_reload_agents"
    loader = _make_loader(agents_folder, tmp_path)
    _write_demo_bot(agents_folder, GREET_TOOLS)
    assert loader.load_one("demo_bot").tools[0]("Alex") == "Hi Alex"

    (agents_folder / "demo_bot" / "phrases.py").write_text(
        'GREETING = "Good morning"\n', encoding="utf-8"
    )
    _write_demo_bot(
        agents_folder,
        'from .phrases import GREETING\n\n'
        'def greet(name: str) -> str:\n'
        '    """Greet someone politely."""\n'
        '    return f"{GREETING}, {name}"\n\n'
        'TOOLS = [greet]\n',
    )
    assert loader.load_one("demo_bot").tools[0]("Alex") == "Good morning, Alex"


def test_load_all_loads_every_shipped_agent(tmp_path: Path) -> None:
    """Every agent in the real agents/ folder imports with its sibling modules."""
    loaded = _make_loader(PROJECT_ROOT / "agents", tmp_path).load_all()

    assert sorted(loaded) == [
        "banyan_research",
        "promoter_finder",
        "tmd_reminder",
        "weather_helper",
    ]
    assert all(spec.tools for spec in loaded.values())
