"""Unit tests for AgentScaffolder and the new-agent templates it renders."""

from pathlib import Path

import pytest

from app.agent_loader import AgentLoader
from app.agent_scaffolder import AgentScaffolder
from app.artifact_store import ArtifactStore
from app.builtin_tools import BuiltinTools
from app.config_loader import PROJECT_ROOT, load_config
from app.evaluator import load_eval_suite
from app.memory_store import MemoryStore
from app.models import ToolContext
from app.python_sandbox import PythonSandbox
from app.upload_store import UploadStore

# Same templates as settings.yaml, but agents land in a folder whose package name
# cannot clash with the real `agents` package already imported by other tests.
TEST_FILES = {
    "__init__.py.tmpl": "scaffold_agents/$agent_id/__init__.py",
    "agent.yaml.tmpl": "scaffold_agents/$agent_id/agent.yaml",
    "tools.py.tmpl": "scaffold_agents/$agent_id/tools.py",
    "evals.yaml.tmpl": "scaffold_agents/$agent_id/evals.yaml",
    "test_tools.py.tmpl": "tests/test_${agent_id}_tools.py",
}


def _make_scaffolder(tmp_path: Path) -> AgentScaffolder:
    """Create a scaffolder that renders the real templates into tmp_path."""
    templates_folder = PROJECT_ROOT / load_config()["scaffold"]["templates_folder"]
    return AgentScaffolder(templates_folder, tmp_path, TEST_FILES)


def test_settings_map_every_template_file() -> None:
    """settings.yaml names exactly the template files that exist."""
    scaffold_settings = load_config()["scaffold"]
    templates_folder = PROJECT_ROOT / scaffold_settings["templates_folder"]

    on_disk = sorted(path.name for path in templates_folder.iterdir())
    assert sorted(scaffold_settings["files"]) == on_disk == sorted(TEST_FILES)


def test_scaffold_creates_an_agent_that_loads_and_runs(tmp_path: Path) -> None:
    """A scaffolded agent loads with its builtins, its tools work, its evals parse."""
    result = _make_scaffolder(tmp_path).scaffold(
        "demo_helper", "Demo Helper", 'Counts "words".'
    )

    assert result.skipped == []
    assert sorted(path.relative_to(tmp_path).as_posix() for path in result.created) == [
        "scaffold_agents/demo_helper/__init__.py",
        "scaffold_agents/demo_helper/agent.yaml",
        "scaffold_agents/demo_helper/evals.yaml",
        "scaffold_agents/demo_helper/tools.py",
        "tests/test_demo_helper_tools.py",
    ]

    loader = AgentLoader(
        agents_folder=tmp_path / "scaffold_agents",
        agent_config_name="agent.yaml",
        tools_file_name="tools.py",
        default_model="gemma4:latest",
        builtin_tools=BuiltinTools(
            MemoryStore(tmp_path / "factory.db"),
            PythonSandbox(tmp_path / "sandbox", 5, 1000, 1_000_000),
        ),
    )
    agent = loader.load_one("demo_helper")
    assert (agent.name, agent.description, agent.model) == (
        "Demo Helper",
        'Counts "words".',
        "gemma4:latest",
    )
    tools = {tool.__name__: tool for tool in agent.tools}
    assert list(tools) == [
        "count_words",
        "add_session_note",
        "remember_user_fact",
        "recall_user_facts",
    ]
    assert tools["count_words"]("to be or not to be")["word_count"] == 6

    context = ToolContext(
        "demo_helper",
        "s1",
        {},
        ArtifactStore(tmp_path / "artifacts", "/a"),
        UploadStore(tmp_path / "uploads", 1000, [".csv"]),
    )
    tools["add_session_note"]("Buy milk", context)
    assert context.state == {"notes": ["Buy milk"]}

    suite = load_eval_suite(tmp_path / "scaffold_agents/demo_helper/evals.yaml")
    named_tools = {name for case in suite.cases for name in case.expect_tools}
    assert named_tools <= set(tools)


def test_scaffold_rerun_skips_existing_files_and_keeps_edits(tmp_path: Path) -> None:
    """Running the scaffolder again writes nothing and leaves edited files alone."""
    scaffolder = _make_scaffolder(tmp_path)
    first = scaffolder.scaffold("demo_helper", "Demo Helper", "Counts words.")
    tools_file = tmp_path / "scaffold_agents/demo_helper/tools.py"
    tools_file.write_text("TOOLS = []\n", encoding="utf-8")

    second = scaffolder.scaffold("demo_helper", "Other Name", "Other text.")

    assert second.created == []
    assert sorted(second.skipped) == sorted(first.created)
    assert tools_file.read_text(encoding="utf-8") == "TOOLS = []\n"


@pytest.mark.parametrize(
    "agent_id", ["RecipeHelper", "recipe-helper", "1st_agent", "class", ""]
)
def test_scaffold_rejects_ids_that_are_not_snake_case(
    tmp_path: Path, agent_id: str
) -> None:
    """Ids that cannot be Python package names fail before any file is written."""
    with pytest.raises(ValueError):
        _make_scaffolder(tmp_path).scaffold(agent_id, "Name", "Text.")

    assert list(tmp_path.iterdir()) == []
