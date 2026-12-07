"""Unit tests for AgentLoader folder discovery and dynamic tools.py loading."""

from pathlib import Path

from app.agent_loader import AgentLoader


def test_load_all_discovers_agent_yaml_and_tools(tmp_path: Path) -> None:
    """AgentLoader reads agent.yaml and registers functions from tools.py."""
    agent_dir = tmp_path / "demo_bot"
    agent_dir.mkdir()
    (agent_dir / "agent.yaml").write_text(
        'name: "Demo Bot"\n'
        'description: "Says hello."\n'
        'model: ""\n'
        'memory_enabled: false\n'
        'system_prompt: "Be helpful."\n',
        encoding="utf-8",
    )
    (agent_dir / "tools.py").write_text(
        'def greet(name: str) -> str:\n'
        '    """Greet someone."""\n'
        '    return f"Hi {name}"\n\n'
        'TOOLS = [greet]\n',
        encoding="utf-8",
    )

    loader = AgentLoader(
        agents_folder=tmp_path,
        agent_config_name="agent.yaml",
        tools_file_name="tools.py",
        default_model="gemma4:latest",
    )
    loaded = loader.load_all()

    assert list(loaded.keys()) == ["demo_bot"]
    assert loaded["demo_bot"].model == "gemma4:latest"
    assert len(loaded["demo_bot"].tools) == 1
    assert loaded["demo_bot"].tools[0]("Alex") == "Hi Alex"
