"""Unit tests for ToolRegistry schema generation and safe execution."""

from pathlib import Path
from typing import Optional

from app.artifact_store import ArtifactStore
from app.models import ToolContext
from app.tool_registry import ToolRegistry
from app.upload_store import UploadStore


def add_numbers(left: int, right: int = 1) -> dict[str, int]:
    """Add two integers together."""
    return {"sum": left + right}


def failing_tool(name: str) -> str:
    """Always raise an error to test safe error handling."""
    raise ValueError(f"Bad input: {name}")


def tag_notes(
    tags: list[str],
    title: str | None,
    limit: Optional[int] = None,
    tool_context: ToolContext | None = None,
) -> dict[str, str]:
    """Tag notes and report which session asked."""
    return {"session": tool_context.session_id if tool_context else "none"}


def test_build_ollama_schemas_maps_lists_optionals_and_hides_context() -> None:
    """list[str] gets item types, X | None is optional, tool_context is hidden."""
    schema = ToolRegistry([tag_notes]).build_ollama_schemas()[0]["function"]

    assert schema["parameters"]["properties"] == {
        "tags": {"type": "array", "items": {"type": "string"}},
        "title": {"type": "string"},
        "limit": {"type": "integer"},
    }
    assert schema["parameters"]["required"] == ["tags"]


def test_execute_injects_context_only_into_tools_that_ask(tmp_path: Path) -> None:
    """A tool declaring tool_context receives the turn's context; others do not."""
    context = ToolContext(
        agent_id="notes_bot",
        session_id="sess-7",
        state={},
        artifacts=ArtifactStore(tmp_path / "artifacts", "/artifacts"),
        uploads=UploadStore(tmp_path / "uploads", 1000, [".csv"]),
    )
    registry = ToolRegistry([tag_notes, add_numbers])

    tagged = registry.execute("tag_notes", {"tags": ["a"], "title": "x"}, context)
    added = registry.execute("add_numbers", {"left": 1}, context)

    assert tagged.result == {"session": "sess-7"}
    assert tagged.arguments == {"tags": ["a"], "title": "x"}
    assert added.result == {"sum": 2}


def test_build_ollama_schemas_reads_types_and_required_params() -> None:
    """Schema builder captures parameter types, required fields, and docstring."""
    registry = ToolRegistry([add_numbers])
    schemas = registry.build_ollama_schemas()

    assert len(schemas) == 1
    function_schema = schemas[0]["function"]
    assert function_schema["name"] == "add_numbers"
    assert function_schema["description"] == "Add two integers together."
    assert function_schema["parameters"]["properties"]["left"]["type"] == "integer"
    assert function_schema["parameters"]["required"] == ["left"]


def test_execute_valid_tool_returns_success_trace() -> None:
    """Running a registered tool returns its value and succeeded=True."""
    registry = ToolRegistry([add_numbers])
    trace = registry.execute("add_numbers", {"left": 4, "right": 6})

    assert trace.succeeded is True
    assert trace.result == {"sum": 10}


def test_execute_unknown_tool_returns_error_trace() -> None:
    """Calling a missing tool does not crash and marks succeeded=False."""
    registry = ToolRegistry([])
    trace = registry.execute("does_not_exist", {})

    assert trace.succeeded is False
    assert "Unknown tool" in trace.result["error"]


def test_execute_failing_tool_catches_exception() -> None:
    """Exceptions raised inside a tool are captured cleanly in the trace."""
    registry = ToolRegistry([failing_tool])
    trace = registry.execute("failing_tool", {"name": "test"})

    assert trace.succeeded is False
    assert "Bad input: test" in trace.result["error"]
