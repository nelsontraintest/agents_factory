"""Simple Agent Factory: start the local Playground for all your Ollama agents.

Run from any folder with:  python main.py
"""

import logging

import uvicorn

from app.agent_loader import AgentLoader
from app.agent_runner import AgentRunner
from app.config_loader import PROJECT_ROOT, load_config
from app.memory_store import MemoryStore
from app.models import FactoryServices
from app.ollama_client import OllamaClient
from app.playground_server import PlaygroundServer


def build_server(config: dict) -> PlaygroundServer:
    """Create and wire together every component of the Agent Factory."""
    memory_store = MemoryStore(
        database_file=PROJECT_ROOT / config["storage"]["database_file"],
    )
    ollama_client = OllamaClient(
        base_url=config["ollama"]["base_url"],
        timeout_seconds=config["ollama"]["timeout_seconds"],
    )
    loader = AgentLoader(
        agents_folder=PROJECT_ROOT / config["agent"]["agents_folder"],
        agent_config_name=config["agent"]["agent_config_name"],
        tools_file_name=config["agent"]["tools_file_name"],
        default_model=config["ollama"]["default_model"],
    )
    runner = AgentRunner(
        ollama_client=ollama_client,
        memory_store=memory_store,
        max_tool_steps=config["agent"]["max_tool_steps"],
        max_history_messages=config["agent"]["max_history_messages"],
    )
    services = FactoryServices(
        loader=loader,
        runner=runner,
        memory_store=memory_store,
        ollama_client=ollama_client,
    )
    return PlaygroundServer(
        app_name=config["app"]["name"],
        playground_file=PROJECT_ROOT / config["server"]["playground_file"],
        history_limit=config["agent"]["max_history_messages"],
        services=services,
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
