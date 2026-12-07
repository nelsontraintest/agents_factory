"""Unit tests for AgentLoader folder discovery and dynamic tools.py loading."""

from pathlib import Path

from app.agent_loader import AgentLoader
from app.config_loader import PROJECT_ROOT

AGENT_YAML = (
    'name: "Demo Bot"\n'
    'description: "Says hello."\n'
    'model: ""\n'
    'memory_enabled: false\n'
    'system_prompt: "Be helpful."\n'
)


def _make_loader(agents_folder: Path) -> AgentLoader:
    """Create a loader with the project's standard file names."""
    return AgentLoader(
        agents_folder=agents_folder,
        agent_config_name="agent.yaml",
        tools_file_name="tools.py",
        default_model="gemma4:latest",
    )


def _write_demo_bot(agents_folder: Path, tools_source: str) -> None:
    """Create agents_folder/demo_bot with agent.yaml and the given tools.py."""
    agent_dir = agents_folder / "demo_bot"
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "agent.yaml").write_text(AGENT_YAML, encoding="utf-8")
    (agent_dir / "tools.py").write_text(tools_source, encoding="utf-8")


def test_load_all_discovers_agent_yaml_and_tools(tmp_path: Path) -> None:
    """AgentLoader reads agent.yaml and registers functions from tools.py."""
    agents_folder = tmp_path / "loader_discover_agents"
    _write_demo_bot(
        agents_folder,
        'def greet(name: str) -> str:\n'
        '    """Greet someone."""\n'
        '    return f"Hi {name}"\n\n'
        'TOOLS = [greet]\n',
    )

    loaded = _make_loader(agents_folder).load_all()

    assert list(loaded.keys()) == ["demo_bot"]
    assert loaded["demo_bot"].model == "gemma4:latest"
    assert len(loaded["demo_bot"].tools) == 1
    assert loaded["demo_bot"].tools[0]("Alex") == "Hi Alex"


def test_load_one_picks_up_edited_tools_and_sibling_modules(tmp_path: Path) -> None:
    """Reloading an agent runs its edited tools.py, which can import a sibling."""
    agents_folder = tmp_path / "loader_reload_agents"
    loader = _make_loader(agents_folder)
    _write_demo_bot(
        agents_folder,
        'def greet(name: str) -> str:\n'
        '    """Greet someone."""\n'
        '    return f"Hi {name}"\n\n'
        'TOOLS = [greet]\n',
    )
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


def test_load_all_loads_every_shipped_agent() -> None:
    """Every agent in the real agents/ folder imports with its sibling modules."""
    loaded = _make_loader(PROJECT_ROOT / "agents").load_all()

    assert sorted(loaded) == [
        "banyan_research",
        "promoter_finder",
        "tmd_reminder",
        "weather_helper",
    ]
    assert all(spec.tools for spec in loaded.values())
