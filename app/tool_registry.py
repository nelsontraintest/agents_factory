"""Register plain Python functions as tools that an Ollama model can call."""

import inspect
import time
from types import NoneType, UnionType
from typing import Any, Callable, Union, get_args, get_origin

from app.models import ToolCallTrace, ToolContext

# Map Python type hints to JSON Schema types expected by Ollama.
PYTHON_TO_JSON_TYPE: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}

# A tool that declares this parameter receives the turn's ToolContext.
CONTEXT_PARAMETER = "tool_context"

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

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        context: ToolContext | None = None,
    ) -> ToolCallTrace:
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

        # Hand the turn's context to tools that ask for it; the model never sees it.
        function = self._tools[tool_name]
        call_arguments = dict(arguments)
        if CONTEXT_PARAMETER in inspect.signature(function).parameters:
            call_arguments[CONTEXT_PARAMETER] = context

        # Run the tool function and catch errors so one bad tool does not crash chat.
        try:
            result = function(**call_arguments)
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
        properties: dict[str, dict[str, Any]] = {}
        required: list[str] = []

        # Read each parameter's type hint and whether the model must fill it in.
        for param_name, param in signature.parameters.items():
            if param_name == CONTEXT_PARAMETER:
                continue
            annotation, is_optional = self._unwrap_optional(param.annotation)
            properties[param_name] = self._json_schema_for(annotation)
            if param.default is inspect.Parameter.empty and not is_optional:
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

    def _unwrap_optional(self, annotation: Any) -> tuple[Any, bool]:
        """Turn `X | None` or Optional[X] into (X, True); leave other hints as is."""
        if get_origin(annotation) not in (Union, UnionType):
            return annotation, False
        inner_types = [arg for arg in get_args(annotation) if arg is not NoneType]
        if len(inner_types) != 1:
            return annotation, False
        return inner_types[0], True

    def _json_schema_for(self, annotation: Any) -> dict[str, Any]:
        """Map one type hint to JSON Schema; list[X] also describes its items."""
        origin = get_origin(annotation)
        if origin is list and get_args(annotation):
            item_type = get_args(annotation)[0]
            return {"type": "array", "items": self._json_schema_for(item_type)}
        json_type = PYTHON_TO_JSON_TYPE.get(origin or annotation, "string")
        return {"type": json_type}
