"""FastAPI server powering the local Agent Factory Playground UI."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.models import AgentSpec, FactoryServices
from app.tool_registry import ToolRegistry

# Session IDs become artifact folder names, so allow only safe characters.
SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]+$"


class ChatRequest(BaseModel):
    """JSON body sent by the Playground when the user sends a message."""

    agent_id: str
    session_id: str = Field(pattern=SESSION_ID_PATTERN)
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
        services: FactoryServices,
    ) -> None:
        """Create the FastAPI app and attach all Playground routes."""
        self._app_name = app_name
        self._playground_file = playground_file
        self._loader = services.loader
        self._runner = services.runner
        self._memory_store = services.memory_store
        self._ollama_client = services.ollama_client
        self._artifact_store = services.artifact_store
        self._upload_store = services.upload_store
        self.api = FastAPI(title=app_name)
        self._register_routes()

        # Serve files that tools saved, e.g. /artifacts/<agent>/<session>/<file>.
        self.api.mount(
            self._artifact_store.url_prefix,
            StaticFiles(directory=self._artifact_store.root_folder),
            name="artifacts",
        )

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
            self._get_session,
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
        self.api.add_api_route(
            "/api/uploads/{agent_id}",
            self._upload_file,
            methods=["POST"],
        )
        self.api.add_api_route(
            "/api/uploads/{agent_id}",
            self._list_uploads,
            methods=["GET"],
        )
        self.api.add_api_route(
            "/api/uploads/{agent_id}/{filename}",
            self._delete_upload,
            methods=["DELETE"],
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
        """Run one turn and return reply, traces, cards, state, and artifacts."""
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
            **self._session_extras(request.agent_id, request.session_id),
        }

    def _list_sessions(self, agent_id: str) -> dict[str, Any]:
        """Return saved conversation sessions for one agent."""
        return {"sessions": self._memory_store.list_sessions(agent_id)}

    def _get_session(self, agent_id: str, session_id: str) -> dict[str, Any]:
        """Return a session's transcript with traces and cards, state, and artifacts."""
        return {
            "messages": self._memory_store.get_transcript(agent_id, session_id),
            **self._session_extras(agent_id, session_id),
        }

    def _session_extras(self, agent_id: str, session_id: str) -> dict[str, Any]:
        """Return the session's saved state and its artifact files."""
        return {
            "state": self._memory_store.get_state(agent_id, session_id),
            "artifacts": self._artifact_store.list_files(agent_id, session_id),
        }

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
        """Delete one saved memory by ID."""
        deleted = self._memory_store.delete_memory(memory_id)
        return {"deleted": deleted}

    async def _upload_file(
        self,
        agent_id: str,
        filename: str,
        request: Request,
    ) -> dict[str, Any]:
        """Save the raw request body as one of the agent's uploaded files."""
        # The body is the file itself, so no multipart parser is needed.
        self._require_agent(agent_id)
        data = await request.body()
        try:
            saved = self._upload_store.save(agent_id, filename, data)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"saved": saved, "uploads": self._upload_store.list_files(agent_id)}

    def _list_uploads(self, agent_id: str) -> dict[str, Any]:
        """Return the agent's uploaded files and the upload limits for the picker."""
        self._require_agent(agent_id)
        return {
            "uploads": self._upload_store.list_files(agent_id),
            "allowed_extensions": self._upload_store.allowed_extensions,
            "max_bytes": self._upload_store.max_bytes,
        }

    def _delete_upload(self, agent_id: str, filename: str) -> dict[str, Any]:
        """Delete one uploaded file and return the remaining uploads."""
        self._require_agent(agent_id)
        try:
            deleted = self._upload_store.delete(agent_id, filename)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"deleted": deleted, "uploads": self._upload_store.list_files(agent_id)}

    def _require_agent(self, agent_id: str) -> None:
        """Answer 404 unless agent_id names an agent folder."""
        if not self._loader.has_agent(agent_id):
            raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found.")

    def _serialize_agent(self, agent: AgentSpec) -> dict[str, Any]:
        """Convert an AgentSpec into JSON-friendly metadata for the Playground UI."""
        # agent.tools includes the builtin tools the loader added.
        return {
            "agent_id": agent.agent_id,
            "name": agent.name,
            "description": agent.description,
            "model": agent.model,
            "builtin_tools": agent.builtin_tools,
            "example_prompts": agent.example_prompts,
            "tools": ToolRegistry(agent.tools).list_summaries(),
        }
