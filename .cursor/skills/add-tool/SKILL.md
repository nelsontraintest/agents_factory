---
name: add-tool
description: Add a Python function tool, free external API tool, or local persistence tool to an existing agent in agents/<agent_id>/tools.py. Use when the user asks to add a tool, capability, API call, or database feature to an agent.
---

# Add a Tool to an Agent

Equip an existing agent under `agents/<agent_id>/` with a new deterministic Python tool.

## First, check the builtin tools

Some capabilities are shared builtins switched on in `agent.yaml`, not written per agent:

- `memory`: `remember_user_fact` and `recall_user_facts`. Saved facts are added to the
  system prompt in every later session.
- `python_sandbox`: `run_python(code)` for exact math and data analysis. Runs in a
  per-session folder with a timeout. Convenience isolation, not a security boundary.

```yaml
builtin_tools: [memory, python_sandbox]   # [] for none; unknown names fail at load
```

## Tool Contract (Required for Ollama Tool Calling)

Every tool function in `agents/<agent_id>/tools.py` MUST:
1. Use explicit type hints on all parameters (`str`, `int`, `float`, `bool`, `list[str]`,
   `X | None` for optional) and return a JSON-serializable `dict` or `list`.
2. Start with a docstring saying *when* the model should call it and what it returns.
   The registry sends the docstring to the model as the tool description.
3. Validate bad inputs at the top and return `{"error": "..."}` cleanly.
4. Keep functions short (under 25 lines) with comments on network/file/logic steps.
5. Be added to the module's `TOOLS = [...]` list at the bottom of `tools.py`.

## Session state and artifacts: `tool_context`

Declare a parameter named `tool_context` to receive the turn's `ToolContext`. The model
never sees it; the registry fills it in.

```python
from app.models import ToolContext

def add_to_cart(item: str, tool_context: ToolContext) -> dict:
    """Add an item to this chat's cart and return the whole cart."""
    cart = tool_context.state.setdefault("cart", [])  # saved after the turn, State tab
    cart.append(item)
    saved = tool_context.save_artifact("cart.txt", "\n".join(cart))  # Artifacts tab
    return {"cart": cart, "file_url": saved["url"]}
```

- `tool_context.state`: a dict scratchpad for this session, saved after every turn.
- `tool_context.save_artifact(filename, data)`: writes bytes or text to
  `output/artifacts/<agent>/<session>/` and returns `{"filename", "url", "size_bytes"}`.
  Images (png, jpg, gif, webp, svg) show inline in the Artifacts tab.
- `tool_context.uploads_folder`: the folder of files the user sent with the Playground
  **Upload** button, `output/uploads/<agent>/`. It belongs to the agent, not the chat,
  so every session reads the same files; treat it as the user's data store.
  `tool_context.list_uploads()` returns `{"filename", "size_bytes", "modified_at"}` per
  file. Evals point it at an empty throwaway folder.

## Optional Rich UI Card

Include a `"card"` (or a `"cards"` list) in the returned dict to render it in the
Playground chat. `fields`, `table`, and `image_url` are each optional.

```python
return {
    "status": "ok",
    "data": result,
    "card": {
        "title": "Card Title",
        "subtitle": "Short subtitle",
        "fields": {"Key 1": "Value 1", "Key 2": "Value 2"},
        "table": {"columns": ["Name", "Qty"], "rows": [["Apple", 3], ["Pear", 1]]},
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
3. Add a case for the tool to `agents/<agent_id>/evals.yaml`. If the tool writes real
   files or databases, add it to `blocked_tools` (see the **eval-agent** skill).
4. Run `python -m pytest` and `python scripts/eval_agent.py <agent_id>`; both must pass.
