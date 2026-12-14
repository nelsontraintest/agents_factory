"""Simple Agent Factory: start the local Playground for all your Ollama agents.

Run from any folder with:  python main.py
"""

import logging

import uvicorn

from app.agent_loader import AgentLoader
from app.agent_runner import AgentRunner
from app.artifact_store import ArtifactStore
from app.builtin_tools import BuiltinTools
from app.config_loader import PROJECT_ROOT, load_config
from app.memory_store import MemoryStore
from app.models import FactoryServices
from app.ollama_client import OllamaClient
from app.playground_server import PlaygroundServer
from app.python_sandbox import PythonSandbox
from app.upload_store import UploadStore


def build_services(config: dict) -> FactoryServices:
    """Create and wire together every engine component of the Agent Factory."""
    memory_store = MemoryStore(
        database_file=PROJECT_ROOT / config["storage"]["database_file"],
    )
    artifact_store = ArtifactStore(
        root_folder=PROJECT_ROOT / config["storage"]["artifacts_folder"],
        url_prefix=config["storage"]["artifacts_url"],
    )
    upload_store = UploadStore(
        root_folder=PROJECT_ROOT / config["storage"]["uploads_folder"],
        max_bytes=config["uploads"]["max_bytes"],
        allowed_extensions=config["uploads"]["allowed_extensions"],
    )
    ollama_client = OllamaClient(
        base_url=config["ollama"]["base_url"],
        timeout_seconds=config["ollama"]["timeout_seconds"],
    )
    sandbox = PythonSandbox(
        working_folder=PROJECT_ROOT / config["sandbox"]["working_folder"],
        timeout_seconds=config["sandbox"]["timeout_seconds"],
        max_output_chars=config["sandbox"]["max_output_chars"],
        max_file_bytes=config["sandbox"]["max_file_bytes"],
    )
    loader = AgentLoader(
        agents_folder=PROJECT_ROOT / config["agent"]["agents_folder"],
        agent_config_name=config["agent"]["agent_config_name"],
        tools_file_name=config["agent"]["tools_file_name"],
        default_model=config["ollama"]["default_model"],
        builtin_tools=BuiltinTools(memory_store=memory_store, sandbox=sandbox),
    )
    runner = AgentRunner(
        ollama_client=ollama_client,
        memory_store=memory_store,
        artifact_store=artifact_store,
        upload_store=upload_store,
        max_tool_steps=config["agent"]["max_tool_steps"],
        max_history_messages=config["agent"]["max_history_messages"],
    )
    return FactoryServices(
        loader=loader,
        runner=runner,
        memory_store=memory_store,
        ollama_client=ollama_client,
        artifact_store=artifact_store,
        upload_store=upload_store,
    )


def build_server(config: dict) -> PlaygroundServer:
    """Wrap the engine services in the local Playground web server."""
    return PlaygroundServer(
        app_name=config["app"]["name"],
        playground_file=PROJECT_ROOT / config["server"]["playground_file"],
        services=build_services(config),
    )


def main() -> None:
    """Load settings, build the Playground server, and run it locally."""
    # Step 1: Load every setting once from static/config/settings.yaml.
    config = load_config()
    logging.basicConfig(level=config["app"]["log_level"])

    # Step 2: Build the server and print the local Playground link.
    server = build_server(config)
    host = config["server"]["host"]
    port = config["server"]["port"]
    print(f"Starting {config['app']['name']} at http://{host}:{port}")

    # Step 3: Start the local web server.
    uvicorn.run(server.api, host=host, port=port)


if __name__ == "__main__":
    main()
