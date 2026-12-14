---
name: new-agent
description: Scaffold a new runnable agent folder under agents/<agent_id>/ with agent.yaml, tools.py, evals.yaml, and a starter test for the Simple Agent Factory. Use when the user asks to create, scaffold, or build a new agent in this workspace.
---

# Scaffold a New Agent

Generate the agent with the scaffolder script, then shape it to the brief. Never write the
starter files by hand.

## Workflow

1. **Read the brief.** If `agents/<agent_id>/project_brief.md` exists, read it first.
   Otherwise confirm the `agent_id` (`snake_case`), its purpose, and its first tools.
2. **Scaffold** from the project root:

   ```bash
   .venv/bin/python scripts/new_agent.py <agent_id> --name "<Display Name>" \
       --description "<One sentence for the Playground list.>"
   ```

   It creates `agents/<agent_id>/{__init__.py, agent.yaml, tools.py, evals.yaml}` and
   `tests/test_<agent_id>_tools.py` from `static/templates/new_agent/`. It never
   overwrites a file: existing ones are reported as `skipped`, so rerunning is safe.
   It works even when `project_brief.md` already exists in the folder.
3. **Check the starter runs** before changing it:

   ```bash
   .venv/bin/python -m pytest tests/test_<agent_id>_tools.py
   ```

4. **Shape it to the brief:**
   - `agent.yaml`: write the `system_prompt` (which tool to call when, never invent
     data), set `builtin_tools` (`memory`, `python_sandbox`, or `[]`), and the
     `example_prompts`. Leave `model: ""` to use `ollama.default_model`.
   - `tools.py`: replace `count_words` and `add_session_note` with the real tools,
     following the **add-tool** skill (type hints, docstring, `{"error": ...}` on bad
     input, optional `card` with `fields` and `table`, `tool_context` for session state
     and artifacts). Keep every tool in `TOOLS = [...]`.
   - `tests/test_<agent_id>_tools.py`: test the real tools.
   - `evals.yaml`: replace the example cases with 2-3 read-only cases for the real
     tools, and list data-writing tools in `blocked_tools` (see the **eval-agent** skill).
5. **Verify:**
   - `.venv/bin/python -m pytest` passes.
   - `.venv/bin/python scripts/eval_agent.py <agent_id>` passes against local Ollama.
   - Tell the user to click **Reload** in the Playground to chat with the new agent.
