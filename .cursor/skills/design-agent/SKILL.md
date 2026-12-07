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
   - Should cross-session user memory be on (`builtin_tools: [memory]`, or `[]` for off)?
   - What are 3 example user prompts that prove it works?
2. **Pick a clean folder ID** in `snake_case` (for example `recipe_helper`, `study_coach`).
3. **Write `agents/<agent_id>/project_brief.md`** using the template below.
4. **Stop and review** the brief with the user before scaffolding code, unless they asked to build it immediately.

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
- Cross-session memory (`builtin_tools: [memory]`): on / off (what to remember)

## Example Prompts
- "<Prompt 1>"
- "<Prompt 2>"
- "<Prompt 3>"

## Stretch Ideas
- <Optional future tool or rich UI card>
```
