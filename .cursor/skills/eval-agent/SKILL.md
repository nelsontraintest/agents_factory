---
name: eval-agent
description: Write, run, and act on an agent's evals.yaml cases with scripts/eval_agent.py against local Ollama. Use when the user asks to evaluate, test the quality of, or improve an agent's answers, or after changing an agent's tools or system prompt.
---

# Evaluate and Improve an Agent

Each agent can keep `agents/<agent_id>/evals.yaml`. The script sends every case through
the real agent loop on local Ollama, each case in a new session, and checks the turn.

## evals.yaml

```yaml
blocked_tools: [save_travel_note]   # Tools that write real files or databases

cases:
  - name: "live weather lookup"
    prompt: "What's the weather in Tokyo right now?"
    expect_tools: [get_live_weather]   # each must be called at least once
    reply_contains: ["Tokyo"]          # all must appear, case-insensitive
```

- Every case needs a `name`, a `prompt`, and at least one of `expect_tools` or
  `reply_contains`. Unknown keys and tool names the agent lacks fail before any model call.
- Keep prompts read-only. List every tool that writes real data in `blocked_tools`:
  the model still sees it, but a stand-in runs that writes nothing, and calling it fails
  the case. Memory, artifacts, uploads, and the sandbox already use a throwaway folder
  per run, so an agent that reads `tool_context.uploads_folder` sees no uploads.
- An agent that reads its own data file under `output/` (a database or built graph)
  needs that file before the run. Say how to create it in the evals.yaml header.
- Assert facts from the real data or tool output (a count, a name, a URL), not phrasing.
  Avoid checks that drift with today's date.

## Run

```bash
.venv/bin/python scripts/eval_agent.py <agent_id>
.venv/bin/python scripts/eval_agent.py --all
.venv/bin/python scripts/eval_agent.py <agent_id> --model qwen3.8:latest
```

It prints PASS/FAIL per case with the tools called and each failure reason, writes
`output/evals/<agent_id>_<UTC time>.json` with full replies, and exits 1 if any case fails.

## Improve

1. Run twice; local models vary. One failure out of two runs is a signal, not proof.
2. Read the failing reply in the JSON report. Decide:
   - **Eval bug**: the check is wrong (asserts phrasing, stale data, impossible ask).
     Fix the case.
   - **Agent quality**: the agent skipped a tool, asked the user for data a tool can
     fetch, dropped required details, or called a tool it should not. Fix the
     `system_prompt` (or the tool's docstring) for that behavior.
3. Rerun at least twice and report pass counts before and after the change.
