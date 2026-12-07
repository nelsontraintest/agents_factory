"""FastAPI server powering the local Agent Factory Playground UI."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config_loader import PROJECT_ROOT
from app.models import AgentSpec, FactoryServices
from app.tool_registry import ToolRegistry


class ChatRequest(BaseModel):
    """JSON body sent by the Playground when the user sends a message."""

    agent_id: str
    session_id: str
    message: str
    model: str | None = None


class MemoryRequest(BaseModel):
    """JSON body for manually adding a memory fact from the Playground UI."""

    fact: str


class PlaygroundServer:
    """Wire up the FastAPI routes for chatting, traces, sessions, and memories."""

    def __init__(
        self,
        app_name: str,
        playground_file: Path,
        history_limit: int,
        services: FactoryServices,
    ) -> None:
        """Create the FastAPI app and attach all Playground routes."""
        self._app_name = app_name
        self._playground_file = playground_file
        self._history_limit = history_limit
        self._loader = services.loader
        self._runner = services.runner
        self._memory_store = services.memory_store
        self._ollama_client = services.ollama_client
        self.api = FastAPI(title=app_name)
        self._register_routes()
        self._mount_graph_files()

    def _register_routes(self) -> None:
        """Attach the HTML page and JSON API endpoints to FastAPI."""
        self.api.add_api_route("/", self._serve_ui, methods=["GET"])
        self.api.add_api_route("/api/agents", self._list_agents, methods=["GET"])
        self.api.add_api_route("/api/models", self._list_models, methods=["GET"])
        self.api.add_api_route("/api/chat", self._chat, methods=["POST"])
        self.api.add_api_route(
            "/api/sessions/{agent_id}",
            self._list_sessions,
            methods=["GET"],
        )
        self.api.add_api_route(
            "/api/sessions/{agent_id}/{session_id}",
            self._get_session_messages,
            methods=["GET"],
        )
        self.api.add_api_route(
            "/api/memories/{agent_id}",
            self._list_memories,
            methods=["GET"],
        )
        self.api.add_api_route(
            "/api/memories/{agent_id}",
            self._add_memory,
            methods=["POST"],
        )
        self.api.add_api_route(
            "/api/memories/{memory_id}",
            self._delete_memory,
            methods=["DELETE"],
        )

    def _mount_graph_files(self) -> None:
        """Serve interactive graph HTML files from output/promoter_kg at /graphs."""
        graphs_dir = PROJECT_ROOT / "output" / "promoter_kg"
        graphs_dir.mkdir(parents=True, exist_ok=True)
        self.api.mount(
            "/graphs",
            StaticFiles(directory=str(graphs_dir)),
            name="graphs",
        )

    def _serve_ui(self) -> HTMLResponse:
        """Read and return the single-file Playground HTML page."""
        if not self._playground_file.exists():
            raise HTTPException(status_code=404, detail="Playground HTML not found.")
        html = self._playground_file.read_text(encoding="utf-8")
        return HTMLResponse(content=html)

    def _list_agents(self) -> dict[str, Any]:
        """Reload all agent folders so new agents show up without a server restart."""
        agents = self._loader.load_all()
        items = [self._serialize_agent(spec) for spec in agents.values()]
        return {"app_name": self._app_name, "agents": items}

    def _list_models(self) -> dict[str, Any]:
        """Ask Ollama which local models are installed."""
        try:
            models = self._ollama_client.list_models()
            return {"online": True, "models": models}
        except ConnectionError as error:
            return {"online": False, "models": [], "error": str(error)}

    def _chat(self, request: ChatRequest) -> dict[str, Any]:
        """Run one turn for the selected agent and return reply, traces, and cards."""
        try:
            agent = self._loader.load_one(request.agent_id)
            turn = self._runner.run_turn(
                agent=agent,
                session_id=request.session_id,
                user_message=request.message,
                model_override=request.model,
            )
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except (ValueError, ConnectionError, TimeoutError, RuntimeError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

        return {
            "session_id": turn.session_id,
            "reply": turn.reply,
            "model_used": turn.model_used,
            "traces": [asdict(trace) for trace in turn.traces],
            "cards": turn.cards,
        }

    def _list_sessions(self, agent_id: str) -> dict[str, Any]:
        """Return saved conversation sessions for one agent."""
        return {"sessions": self._memory_store.list_sessions(agent_id)}

    def _get_session_messages(self, agent_id: str, session_id: str) -> dict[str, Any]:
        """Return recent messages in a saved session."""
        messages = self._memory_store.get_recent_messages(
            agent_id,
            session_id,
            limit=self._history_limit,
        )
        return {"messages": messages}

    def _list_memories(self, agent_id: str) -> dict[str, Any]:
        """Return all remembered user facts for one agent."""
        return {"memories": self._memory_store.list_memories(agent_id)}

    def _add_memory(self, agent_id: str, request: MemoryRequest) -> dict[str, str]:
        """Save a new memory fact for an agent from the UI."""
        try:
            return self._memory_store.add_memory(agent_id, request.fact)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    def _delete_memory(self, memory_id: int) -> dict[str, bool]:
        """Delete one saved memory fact by ID."""
        deleted = self._memory_store.delete_memory(memory_id)
        return {"deleted": deleted}

    def _serialize_agent(self, agent: AgentSpec) -> dict[str, Any]:
        """Convert an AgentSpec into JSON-friendly metadata for the Playground UI."""
        registry = ToolRegistry(agent.tools)
        tool_summaries = registry.list_summaries()
        if agent.memory_enabled:
            tool_summaries.append(
                {
                    "name": "remember_user_fact",
                    "description": "Save a durable fact about the user across sessions.",
                }
            )
            tool_summaries.append(
                {
                    "name": "recall_user_facts",
                    "description": "Recall saved facts about the user.",
                }
            )
        return {
            "agent_id": agent.agent_id,
            "name": agent.name,
            "description": agent.description,
            "model": agent.model,
            "memory_enabled": agent.memory_enabled,
            "example_prompts": agent.example_prompts,
            "tools": tool_summaries,
        }
