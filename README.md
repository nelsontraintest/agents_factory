# Simple Agent Factory

A lightweight, 100% local Python framework for building and testing many AI agents
using **Ollama**—no cloud accounts, no API keys, and no heavy agent SDKs.

## What You Get
- **One tiny shared engine** (`app/`) handling the Ollama chat loop, tool calling,
  traces, SQLite sessions, and cross-session user memory.
- **One local Playground UI** (`http://127.0.0.1:8000`) with an agent switcher,
  model switcher, tool list, rich cards, live tool-call traces, and a memory inspector.
- **Drop-in agents**: every new agent is just a folder under `agents/<your_agent>/`
  containing `agent.yaml` and `tools.py`.
- **Reusable Cursor Skills** under `.cursor/skills/` (`design-agent`, `new-agent`,
  `add-tool`) so you can spin up new agents in minutes.
- **Starter research agent**: `agents/banyan_research/` indexes *Under the Banyan Tree*
  YouTube captions into SQLite and answers economics questions with citations.

## Setup

```bash
# 1. Create a virtual environment and install dependencies
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# 2. Make sure Ollama is running with a tool-capable model (e.g. gemma4:latest)
ollama list

# 3. yt-dlp is required for Banyan Tree YouTube caption sync
yt-dlp --version
```

## Run the Playground

```bash
python main.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## Banyan Research Librarian

Sync new episodes from the YouTube playlist into `output/banyan_tree.db`:

```bash
.venv/bin/python scripts/sync_banyan.py --max-new 8
.venv/bin/python scripts/sync_banyan.py --stats-only
```

Then open the Playground, pick **Banyan Research Librarian**, and ask questions like:
- "What have they said about data centres or AI hardware in Asia?"
- "Summarise the India diversification discussion and cite the episode."

Optional daily sync with macOS `launchd` / cron:
```bash
# Example cron (every day at 08:00)
0 8 * * * cd "/absolute/path/to/1st agent" && .venv/bin/python scripts/sync_banyan.py --max-new 5
```

## Run the Tests

```bash
python -m pytest
```

## Where Settings Live
- Global factory settings (Ollama URL, default model, port, limits, DB path):
  `static/config/settings.yaml`
- Per-agent settings (name, model, system prompt, `builtin_tools` such as `[memory]`,
  example prompts): `agents/<agent_name>/agent.yaml`
- Banyan playlist / chunk / search settings:
  `agents/banyan_research/config.yaml`

## Python Sandbox
Agents that list `python_sandbox` in `builtin_tools` (today: Promoter Finder) get a
`run_python` tool for exact math and data analysis. It runs the code with `python -I`
in a per-session folder under `output/sandbox/`, with only `PATH` in its environment,
a timeout, capped output, and CPU and file-size limits (the `sandbox` section of
`static/config/settings.yaml`). This is convenience isolation, not a security
boundary: the code runs as your user and can read and write your files.

## Creating a New Agent
Ask Cursor:
- *"Design a new agent for [your idea]"* (uses `design-agent`)
- *"Create a new agent from that brief"* (uses `new-agent`)
- *"Add a tool to [agent] that does [X]"* (uses `add-tool`)

Then click **Reload** in the Playground—your new agent appears immediately!

## Where Runtime Data Is Saved
- Chat sessions (with traces and cards), session state, and cross-session memory:
  `output/factory.db`
- Files tools save per session: `output/artifacts/<agent>/<session>/`, served at
  `/artifacts/...`
- Banyan Tree transcripts library: `output/banyan_tree.db`
- Agent-specific files (e.g. weather notes): `output/*.json`
