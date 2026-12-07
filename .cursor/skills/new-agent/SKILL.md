---
name: new-agent
description: Scaffold a new runnable agent folder under agents/<agent_id>/ with agent.yaml and tools.py for the Simple Agent Factory. Use when the user asks to create, scaffold, or build a new agent in this workspace.
---

# Scaffold a New Agent

Create a self-contained agent folder that the Playground auto-discovers immediately.

## Workflow

1. **Check for a brief**: If `agents/<agent_id>/project_brief.md` exists, read it first. Otherwise confirm the agent's `agent_id` (`snake_case`), purpose, and initial tools.
2. **Create `agents/<agent_id>/agent.yaml`** with every required field:

```yaml
# Configuration for <Agent Display Name>.

name: "<Agent Display Name>"
description: "<One-sentence summary shown in the Playground sidebar.>"
model: "gemma4:latest"          # Local Ollama model (leave empty to use settings.yaml default)
builtin_tools: [memory]         # Shared tools to switch on; [] for none. memory adds remember_user_fact and recall_user_facts

system_prompt: |
  You are <role>.
  - Always call your tools for real data—never make up results.
  - Keep answers concise and helpful.

example_prompts:
  - "<Example prompt 1>"
  - "<Example prompt 2>"
  - "<Example prompt 3>"
```

3. **Create `agents/<agent_id>/tools.py`**:
   - Write plain Python functions with explicit type hints (`str`, `int`, `float`, `bool`) and clear one-line docstrings (`ToolRegistry` turns these into Ollama tool schemas automatically).
   - Return plain JSON-serializable dicts. Optionally include a `"card"` key (`{"title": ..., "subtitle": ..., "fields": {...}}`) to render a rich card in the Playground.
   - Store any runtime data inside `output/` (never hardcode user home paths).
   - Export all tools at the bottom in `TOOLS = [func_one, func_two]`.
4. **Verify**:
   - Run `python -m pytest` to confirm existing tests still pass.
   - Add a quick unit test in `tests/` for any non-trivial tool logic.
   - Tell the user to click **Reload** in the Playground (`http://127.0.0.1:8000`) to test the new agent right away.
