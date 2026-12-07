---
name: add-tool
description: Add a Python function tool, free external API tool, or local persistence tool to an existing agent in agents/<agent_id>/tools.py. Use when the user asks to add a tool, capability, API call, or database feature to an agent.
---

# Add a Tool to an Agent

Equip an existing agent under `agents/<agent_id>/` with a new deterministic Python tool.

## Tool Contract (Required for Ollama Tool Calling)

Every tool function in `agents/<agent_id>/tools.py` MUST:
1. Use simple, explicit type hints on all parameters (`str`, `int`, `float`, `bool`) and return a JSON-serializable `dict` or `list`.
2. Start with a clear docstring explaining *when* the model should call it and what it returns.
3. Validate bad inputs at the top and return `{"error": "..."}` cleanly.
4. Keep functions short (under 25 lines) with comments on network/file/logic steps.
5. Be added to the module's `TOOLS = [...]` list at the bottom of `tools.py`.

## Optional Rich UI Card

To show a structured visual card in the Playground chat, include a `"card"` key in the returned dict:

```python
return {
    "status": "ok",
    "data": result,
    "card": {
        "title": "Card Title",
        "subtitle": "Short subtitle",
        "fields": {"Key 1": "Value 1", "Key 2": "Value 2"},
    },
}
```

## External API Rules
- Prefer free, no-key APIs when prototyping (for example Open-Meteo, Frankfurter, Wikipedia REST API).
- If an API requires a key, read it from `os.environ["MY_API_KEY"]`—never hardcode keys in `tools.py` or `agent.yaml`.
- Always pass a `timeout=` on `requests.get`/`requests.post`.

## Verification
1. Update `agents/<agent_id>/agent.yaml` (`system_prompt` and `example_prompts`) if the agent needs guidance on when to call the new tool.
2. Write or update a unit test in `tests/` covering the new tool (mocking network calls if external).
3. Run `python -m pytest` and confirm all tests pass.
