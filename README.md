# Simple Agent Factory

Build and test many small AI agents on your own machine. Each agent is a folder of YAML
and plain Python, and one shared engine runs every agent on a local **Ollama** model.
You need no cloud account, no API key, and no agent SDK.

The factory follows the agent harness from Google's *Build with Gemini* Track 3 lab,
rebuilt to run locally. The [lab sections](#what-is-implemented-by-lab-section) below
say what each part became here, and [Not implemented here](#not-implemented-here) lists
the parts that need Google Cloud.

## Setup

```bash
# 1. Create a virtual environment and install dependencies
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# 2. Make sure Ollama is running with a tool-capable model (e.g. gemma4:latest)
ollama list

# 3. yt-dlp is required only for the Banyan Tree YouTube caption sync
yt-dlp --version
```

## Run the Playground

```bash
python main.py
```

Then open `http://127.0.0.1:8000` in your browser.

## What is implemented, by lab section

### Build your first agent: the scaffolder

`scripts/new_agent.py <agent_id>` writes a runnable agent from the templates in
`static/templates/new_agent/`: `agents/<agent_id>/` with `agent.yaml`, `tools.py`,
`evals.yaml`, and `__init__.py`, plus `tests/test_<agent_id>_tools.py`. The starter
tools show a card with a table and a note list kept in session state. It never
overwrites a file, so rerunning it is safe.

### The Playground: sessions, state, and traces

`python main.py` serves one local page with:

- An agent switcher, a model switcher (any installed Ollama model), and the selected
  agent's tools, builtin tools included. **Reload** picks up new or edited agents
  without restarting the server.
- Sessions: start a new one or reopen an old one, with its replies, cards, and traces
  restored.
- An **Upload** button next to the chat box that sends data files (CSV, TSV, JSON,
  TXT, up to 50 MB) to the selected agent. Uploads belong to the agent, not the chat,
  so every session can read them.
- A side panel with four tabs. **Traces** shows every tool call with its arguments,
  result, duration, and success. **State** shows the session scratchpad. **Artifacts**
  lists the agent's uploads (with delete) and the files tools saved in this session,
  with images shown inline. **Memory** lists saved facts, which you can add or delete.

### Design your app: project briefs

The `design-agent` Cursor skill turns an idea into `agents/<agent_id>/project_brief.md`:
goal, tools, storage and memory, rich cards, eval cases, and example prompts.

### Add persistent storage: SQLite and artifacts

SQLite and local files stand in for Firestore and Cloud Storage.

- Chats (with their traces and cards), session state, and memories:
  `output/factory.db`.
- Agent data: each agent keeps its own SQLite or JSON file under `output/`, such as the
  Banyan transcript library (`output/banyan_tree.db`) and the TMD book
  (`output/tmd_reminder.db`).
- Files: a tool calls `tool_context.save_artifact(filename, data)` to write
  `output/artifacts/<agent>/<session>/<file>`, which the Playground serves under
  `/artifacts/`.
- Uploads: files sent with the Upload button land in `output/uploads/<agent>/`. A tool
  reads them from `tool_context.uploads_folder` (`tool_context.list_uploads()` lists
  them). The API is `POST /api/uploads/<agent>?filename=x.csv` with the file as the
  request body, `GET /api/uploads/<agent>`, and `DELETE /api/uploads/<agent>/<file>`.

### Add tools and call external APIs

A tool is a plain function in the agent's `tools.py`, listed in `TOOLS`. The registry
builds the model's tool schema from the type hints (`str`, `int`, `float`, `bool`,
`list[X]`, `X | None`) and the docstring. A tool that declares a `tool_context`
parameter gets the session state and `save_artifact`; the model never sees that
parameter. The Weather & Travel Helper calls the free Open-Meteo API. API keys come from
environment variables, never from code or YAML.

### Run code in a sandbox: `python_sandbox`

Agents that list `python_sandbox` in `builtin_tools` (today: Promoter Finder) get a
`run_python` tool for exact math and data analysis. It runs the code with `python -I`
in a per-session folder under `output/sandbox/`, with only `PATH` in its environment,
a timeout, capped output, and CPU and file-size limits (the `sandbox` section of
`static/config/settings.yaml`). This is convenience isolation, not a security
boundary: the code runs as your user and can read and write your files.

### Add memory: `memory`

`builtin_tools: [memory]` adds `remember_user_fact` and `recall_user_facts`. Facts are
saved per agent and added to that agent's system prompt on every turn, so new sessions
start with them.

### Enrich responses: rich cards

A tool result can include a `card` (or a `cards` list) with a title, subtitle,
`fields`, an optional `table` (`{"columns": [...], "rows": [[...]]}`), and an optional
`image_url`. The Playground renders cards under the reply and escapes all text. Cards
come from tool results; the model does not write UI JSON (A2UI is not used).

### Evaluate and improve: evals

`agents/<agent_id>/evals.yaml` lists cases: a prompt, the tools it must call, and text
the reply must contain. `scripts/eval_agent.py` runs them through the real agent loop
on Ollama, each case in a new session with throwaway storage, so your chats and memories
stay untouched. Tools listed in `blocked_tools` are replaced by stand-ins that write
nothing, so evals never change agent data. The script prints PASS/FAIL per case, writes
a JSON report to `output/evals/`, and exits 1 on any failure.

```bash
.venv/bin/python scripts/eval_agent.py weather_helper
.venv/bin/python scripts/eval_agent.py --all --model qwen3.8:latest
```

## Not implemented here

These lab steps depend on Google Cloud services and have no local version in this repo:

- **Image and video generation** (Gemini image models, Omni). A tool that makes an
  image by other means can still save it with `save_artifact` or show it in a card.
- **Deploying** to Agent Platform, a Cloud Run frontend, and Cloud Trace. The
  Playground is the only UI, and it runs only on your machine.
- **Memory Bank auto-extraction.** Nothing is extracted from chats in the background.
  A fact is saved only when the model calls `remember_user_fact` or you add it in the
  Memory tab.

## Included agents

- **Weather & Travel Helper** (`weather_helper`): live weather from Open-Meteo, local
  travel notes, and memory.
- **Banyan Research Librarian** (`banyan_research`): answers Asia economics questions
  from a local library of *Under the Banyan Tree* captions, with episode citations.
- **Promoter Finder** (`promoter_finder`): builds a Friend-Zone graph from uploaded
  PayMe, credit-card, and geo-district CSVs (or committed sample data) and finds likely
  promoters with centralities, communities, predicted ties, trees, bill-split hosts, and
  layer comparison; saves picked customers as shortlists.
- **TMD Maturity Reminder** (`tmd_reminder`): a relationship manager's book of time
  deposits, upcoming maturities, and renewal scripts.

## Creating a new agent

```bash
.venv/bin/python scripts/new_agent.py recipe_helper --name "Recipe Helper" \
    --description "Suggests meals from what is in the fridge."
.venv/bin/python -m pytest tests/test_recipe_helper_tools.py
.venv/bin/python scripts/eval_agent.py recipe_helper
```

Then click **Reload** in the Playground. The Cursor skills under `.cursor/skills/` walk
through the same loop: `design-agent` (brief), `new-agent` (scaffold and shape),
`add-tool` (tools, state, artifacts, cards), and `eval-agent` (evals and prompt fixes).

## Banyan Research Librarian

Sync new episodes from the YouTube playlist into `output/banyan_tree.db`:

```bash
.venv/bin/python scripts/sync_banyan.py --max-new 8
.venv/bin/python scripts/sync_banyan.py --stats-only
```

Optional daily sync with cron:

```bash
# Example cron (every day at 08:00)
0 8 * * * cd "/absolute/path/to/1st agent" && .venv/bin/python scripts/sync_banyan.py --max-new 5
```

## Promoter Finder

Ask the agent "What data should I upload?" to see the files it reads (`customers.csv`
plus `payme_transfers.csv` and/or `card_transactions.csv`, optional
`customer_locations.csv`, `merchant_locations.csv`, and `survey.csv`) with template
CSVs. Upload them, then ask it to build the graph; it reports any data issues with
row numbers before building. Until you upload a `customers.csv`, it uses the sample
data in `agents/promoter_finder/sample_data/`, which this command rewrites (seeded,
same files every run):

```bash
.venv/bin/python -m agents.promoter_finder.make_sample_data
```

Its evals read `output/promoter_finder/graph.json`, so build the graph from the sample
data before running them.

## Run the tests

```bash
python -m pytest
```

## Where settings live

- Factory settings (Ollama URL, default model, port, limits, storage paths, sandbox
  limits, eval reports folder, scaffold templates): `static/config/settings.yaml`
- Per-agent settings (name, model, system prompt, `builtin_tools`, example prompts):
  `agents/<agent_id>/agent.yaml`
- Per-agent eval cases: `agents/<agent_id>/evals.yaml`
- Banyan playlist, chunking, and search settings: `agents/banyan_research/config.yaml`
- Promoter Finder datasets, scoring, and analysis settings:
  `agents/promoter_finder/config.yaml`

## Where runtime data is saved

- Chats with traces and cards, session state, and memories: `output/factory.db`
- Files tools save per session: `output/artifacts/<agent>/<session>/`
- Files you upload per agent: `output/uploads/<agent>/`
- Sandbox working folders: `output/sandbox/<agent>/<session>/`
- Eval reports: `output/evals/<agent>_<UTC time>.json`
- Agent data: `output/banyan_tree.db`, `output/tmd_reminder.db`,
  `output/promoter_finder/graph.json`, `output/promoter_finder.db` (shortlists), and
  `output/weather_helper_notes.json`
