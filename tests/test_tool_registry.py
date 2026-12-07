"""Unit tests for ToolRegistry schema generation and safe execution."""

from app.tool_registry import ToolRegistry


def add_numbers(left: int, right: int = 1) -> dict[str, int]:
    """Add two integers together."""
    return {"sum": left + right}


def failing_tool(name: str) -> str:
    """Always raise an error to test safe error handling."""
    raise ValueError(f"Bad input: {name}")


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
