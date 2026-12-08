---
name: design-agent
description: Brainstorm a new AI agent idea and write a standardized project_brief.md under agents/<agent_id>/. Use when the user wants to design, plan, or brainstorm a new agent for the Simple Agent Factory.
---

# Design a New Agent

Turn a rough idea into a crisp `agents/<agent_id>/project_brief.md` before writing code.

## Workflow

1. **Clarify the scope in 4 short questions** (skip any the user already answered):
   - What narrow job should this agent do?
   - What 1–3 tools should it have (local calculation, local file/SQLite data, or free public API)?
   - Which builtin tools should be on: `memory` (remember user facts across sessions),
     `python_sandbox` (run Python for exact math or analysis), or none?
   - What are 3 example user prompts that prove it works?
2. **Pick a clean folder ID** in `snake_case` (for example `recipe_helper`, `study_coach`).
3. **Write `agents/<agent_id>/project_brief.md`** using the template below.
4. **Stop and review** the brief with the user before scaffolding code, unless they asked
   to build it immediately. Then use the **new-agent** skill, which runs
   `scripts/new_agent.py` and keeps the brief.

## Brief Template

```markdown
# <Agent Display Name>

## Goal
<2–3 sentences describing the agent's narrow job and who uses it.>

## Tools
1. `<tool_name>(<params>)` — <What it does and what real data/action it performs.>
2. `<tool_name_2>(<params>)` — <What it does.>

## Storage & Memory
- Local data (if any): `<output/<agent_id>_data.json or SQLite table>`
- User uploads (if any): `<files the user sends with Upload, read from tool_context.uploads_folder>`
- Session state (`tool_context.state`): <what to keep for the length of one chat, or none>
- Builtin tools: `builtin_tools: [memory]` / `[memory, python_sandbox]` / `[]` (what to remember)

## Rich Cards
- <Which tool results show as a card, and which as a table (columns)>

## Eval Cases
- "<Read-only prompt>" → calls `<tool_name>`; reply mentions "<text>"
- "<Read-only prompt 2>" → calls `<tool_name_2>`
- Blocked during evals (tools that write real data): `<tool_name>` / none

## Example Prompts
- "<Prompt 1>"
- "<Prompt 2>"
- "<Prompt 3>"

## Stretch Ideas
- <Optional future tool or rich UI card>
```
