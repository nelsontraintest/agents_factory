"""Tests for per-agent uploads: the Playground API routes and ToolContext access."""

import asyncio
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from app.artifact_store import ArtifactStore
from app.models import FactoryServices, ToolContext
from app.playground_server import PlaygroundServer
from app.upload_store import UploadStore

MAX_BYTES = 64


class FakeLoader:
    """Know one agent, shop_bot, the way AgentLoader.has_agent would."""

    def has_agent(self, agent_id: str) -> bool:
        """Return True only for shop_bot."""
        return agent_id == "shop_bot"


def _make_api(tmp_path: Path) -> Any:
    """Build the Playground FastAPI app over temp artifact and upload folders."""
    services = FactoryServices(
        loader=FakeLoader(),
        runner=None,
        memory_store=None,
        ollama_client=None,
        artifact_store=ArtifactStore(tmp_path / "artifacts", "/artifacts"),
        upload_store=UploadStore(tmp_path / "uploads", MAX_BYTES, [".csv", ".json"]),
    )
    return PlaygroundServer("Test", tmp_path / "missing.html", services).api


def _call(
    api: Any,
    method: str,
    path: str,
    query: dict[str, str] | None = None,
    body: bytes = b"",
) -> tuple[int, dict[str, Any]]:
    """Send one HTTP request straight to the ASGI app; return status and JSON body."""
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": urlencode(query or {}).encode(),
        "root_path": "",
        "headers": [(b"host", b"testserver")],
        "client": ("testclient", 50000),
        "server": ("testserver", 80),
    }
    asyncio.run(api(scope, receive, send))
    payload = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return sent[0]["status"], json.loads(payload)


def _names(uploads: list[dict[str, Any]]) -> list[tuple[str, int]]:
    """Reduce upload summaries to (filename, size_bytes) pairs."""
    return [(item["filename"], item["size_bytes"]) for item in uploads]


def test_upload_list_replace_and_delete_round_trip(tmp_path: Path) -> None:
    """An upload is listed, a same-named upload replaces it, and delete removes it."""
    api = _make_api(tmp_path)

    status, body = _call(api, "POST", "/api/uploads/shop_bot", {"filename": "a.csv"}, b"x,y\n1,2\n")
    assert status == 200
    assert body["saved"]["filename"] == "a.csv"
    assert _names(body["uploads"]) == [("a.csv", 8)]

    _call(api, "POST", "/api/uploads/shop_bot", {"filename": "b.json"}, b"{}")
    _call(api, "POST", "/api/uploads/shop_bot", {"filename": "a.csv"}, b"x\n")
    status, body = _call(api, "GET", "/api/uploads/shop_bot")
    assert status == 200
    assert _names(body["uploads"]) == [("a.csv", 2), ("b.json", 2)]
    assert body["allowed_extensions"] == [".csv", ".json"]

    status, body = _call(api, "DELETE", "/api/uploads/shop_bot/a.csv")
    assert (status, body["deleted"]) == (200, True)
    assert _names(body["uploads"]) == [("b.json", 2)]
    status, body = _call(api, "DELETE", "/api/uploads/shop_bot/a.csv")
    assert body["deleted"] is False


def test_upload_rejects_bad_type_oversize_and_unknown_agent(tmp_path: Path) -> None:
    """Disallowed extensions and oversized bodies get 400, unknown agents 404."""
    api = _make_api(tmp_path)

    bad_type = _call(api, "POST", "/api/uploads/shop_bot", {"filename": "run.sh"}, b"ls")
    too_big = _call(
        api, "POST", "/api/uploads/shop_bot", {"filename": "big.csv"}, b"x" * (MAX_BYTES + 1)
    )
    no_agent = _call(api, "POST", "/api/uploads/ghost", {"filename": "a.csv"}, b"x")

    assert bad_type[0] == 400 and "run.sh" in bad_type[1]["detail"]
    assert too_big[0] == 400 and "limit" in too_big[1]["detail"]
    assert no_agent[0] == 404
    assert _call(api, "GET", "/api/uploads/ghost")[0] == 404
    assert _call(api, "GET", "/api/uploads/shop_bot")[1]["uploads"] == []


def test_upload_name_with_folders_stays_in_the_agent_folder(tmp_path: Path) -> None:
    """A filename like ../../evil.csv is saved as evil.csv inside the agent's folder."""
    api = _make_api(tmp_path)

    status, body = _call(
        api, "POST", "/api/uploads/shop_bot", {"filename": "../../evil.csv"}, b"x"
    )

    assert (status, body["saved"]["filename"]) == (200, "evil.csv")
    assert (tmp_path / "uploads" / "shop_bot" / "evil.csv").exists()
    assert not (tmp_path / "evil.csv").exists()
    assert _call(api, "POST", "/api/uploads/shop_bot", {"filename": ".."}, b"x")[0] == 400


def test_tool_context_sees_only_its_own_agents_uploads(tmp_path: Path) -> None:
    """ToolContext.list_uploads and uploads_folder point at the agent's own folder."""
    uploads = UploadStore(tmp_path / "uploads", MAX_BYTES, [".csv"])
    uploads.save("shop_bot", "orders.csv", b"id\n1\n")
    uploads.save("other_bot", "secret.csv", b"x")
    context = ToolContext(
        agent_id="shop_bot",
        session_id="sess-1",
        state={},
        artifacts=ArtifactStore(tmp_path / "artifacts", "/artifacts"),
        uploads=uploads,
    )

    listed = context.list_uploads()

    assert _names(listed) == [("orders.csv", 5)]
    assert set(listed[0]) == {"filename", "size_bytes", "modified_at"}
    assert context.uploads_folder == tmp_path / "uploads" / "shop_bot"
    assert (context.uploads_folder / "orders.csv").read_text() == "id\n1\n"
