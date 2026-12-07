"""Register plain Python functions as tools that an Ollama model can call."""

import inspect
import time
from typing import Any, Callable

from app.models import ToolCallTrace

# Map Python type hints to JSON Schema types expected by Ollama.
PYTHON_TO_JSON_TYPE: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}

MS_PER_SECOND = 1000


class ToolRegistry:
    """Hold an agent's tools, build schemas for the LLM, and execute tool calls."""

    def __init__(self, tools: list[Callable[..., Any]] | None = None) -> None:
        """Create a registry and register any starting tool functions."""
        self._tools: dict[str, Callable[..., Any]] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, function: Callable[..., Any]) -> None:
        """Add one Python function to the registry under its function name."""
        if not callable(function):
            raise TypeError(f"Tool must be a callable function, got {type(function)}")
        self._tools[function.__name__] = function

    def list_summaries(self) -> list[dict[str, str]]:
        """Return each tool's name and one-line summary for the Playground UI."""
        summaries: list[dict[str, str]] = []
        for name, function in self._tools.items():
            doc = inspect.getdoc(function) or "No description provided."
            first_line = doc.splitlines()[0].strip()
            summaries.append({"name": name, "description": first_line})
        return summaries

    def build_ollama_schemas(self) -> list[dict[str, Any]]:
        """Convert all registered functions into Ollama's JSON tool schema list."""
        return [
            self._build_single_schema(function) for function in self._tools.values()
        ]

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> ToolCallTrace:
        """Run one registered tool safely and return a trace of what happened."""
        start_time = time.perf_counter()

        # Fail gracefully if the model invented a tool name that does not exist.
        if tool_name not in self._tools:
            return ToolCallTrace(
                tool_name=tool_name,
                arguments=arguments,
                result={"error": f"Unknown tool '{tool_name}'."},
                duration_ms=0,
                succeeded=False,
            )

        # Run the tool function and catch errors so one bad tool does not crash chat.
        try:
            result = self._tools[tool_name](**arguments)
            succeeded = True
        except Exception as error:
            result = {"error": f"{type(error).__name__}: {error}"}
            succeeded = False

        elapsed_ms = int((time.perf_counter() - start_time) * MS_PER_SECOND)
        return ToolCallTrace(
            tool_name=tool_name,
            arguments=arguments,
            result=result,
            duration_ms=elapsed_ms,
            succeeded=succeeded,
        )

    def _build_single_schema(self, function: Callable[..., Any]) -> dict[str, Any]:
        """Inspect one Python function's signature and docstring to build its schema."""
        signature = inspect.signature(function)
        properties: dict[str, dict[str, str]] = {}
        required: list[str] = []

        # Read each parameter's type hint and whether it has a default value.
        for param_name, param in signature.parameters.items():
            json_type = PYTHON_TO_JSON_TYPE.get(param.annotation, "string")
            properties[param_name] = {"type": json_type}
            if param.default is inspect.Parameter.empty:
                required.append(param_name)

        return {
            "type": "function",
            "function": {
                "name": function.__name__,
                "description": inspect.getdoc(function) or function.__name__,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }
