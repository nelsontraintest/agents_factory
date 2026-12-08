"""Unit tests for loading evals.yaml and running eval cases through AgentRunner."""

from pathlib import Path
from typing import Any

import pytest

from app.agent_runner import AgentRunner
from app.artifact_store import ArtifactStore
from app.evaluator import AgentEvaluator, EvalCase, EvalSuite, load_eval_suite
from app.memory_store import MemoryStore
from app.models import AgentSpec
from app.upload_store import UploadStore

SAVED_ORDERS: list[str] = []


class FakeOllamaClient:
    """Return scripted assistant messages and record what the model was sent."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        """Store scripted assistant messages to pop in order."""
        self._responses = list(responses)
        self.received_messages: list[list[dict[str, Any]]] = []
        self.received_tools: list[list[dict[str, Any]] | None] = []

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Record the prompt and tool schemas, then return the next fake reply."""
        self.received_messages.append(list(messages))
        self.received_tools.append(tools)
        return self._responses.pop(0)


def lookup_price(item: str) -> dict[str, Any]:
    """Return a fake item price."""
    return {"item": item, "price_usd": 12}


def save_order(item: str) -> dict[str, str]:
    """Save an order for the item."""
    SAVED_ORDERS.append(item)
    return {"status": "saved"}


def _tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Build a fake assistant message that asks for one tool call."""
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
    }


def _reply(text: str) -> dict[str, str]:
    """Build a fake final assistant message."""
    return {"role": "assistant", "content": text}


def _evaluate(
    tmp_path: Path,
    responses: list[dict[str, Any]],
    suite: EvalSuite,
) -> tuple[list, FakeOllamaClient]:
    """Run the suite against a shop agent backed by temp storage and a fake model."""
    fake_ollama = FakeOllamaClient(responses)
    runner = AgentRunner(
        ollama_client=fake_ollama,
        memory_store=MemoryStore(tmp_path / "factory.db"),
        artifact_store=ArtifactStore(tmp_path / "artifacts", "/artifacts"),
        upload_store=UploadStore(tmp_path / "uploads", 1000, [".csv"]),
        max_tool_steps=4,
        max_history_messages=10,
    )
    agent = AgentSpec(
        agent_id="shop_bot",
        name="Shop Bot",
        description="Checks prices and saves orders.",
        model="gemma4:latest",
        system_prompt="You help with shopping.",
        builtin_tools=[],
        example_prompts=[],
        folder=tmp_path,
        tools=[lookup_price, save_order],
    )
    return AgentEvaluator(runner).run_suite(agent, suite), fake_ollama


def _price_case(**overrides: Any) -> EvalCase:
    """Build the matcha price case, with any fields replaced."""
    fields = {
        "name": "price",
        "prompt": "Price of matcha?",
        "expect_tools": ["lookup_price"],
        "reply_contains": ["matcha"],
    }
    fields.update(overrides)
    return EvalCase(**fields)


def test_load_eval_suite_reads_cases_and_blocked_tools(tmp_path: Path) -> None:
    """A well-formed evals.yaml becomes an EvalSuite; omitted lists become empty."""
    eval_file = tmp_path / "evals.yaml"
    eval_file.write_text(
        "blocked_tools: [save_order]\n"
        "cases:\n"
        "  - name: price\n"
        "    prompt: Price of matcha?\n"
        "    expect_tools: [lookup_price]\n"
        "  - name: greeting\n"
        "    prompt: Say hi\n"
        "    reply_contains: [hi]\n",
        encoding="utf-8",
    )

    assert load_eval_suite(eval_file) == EvalSuite(
        cases=[
            EvalCase("price", "Price of matcha?", ["lookup_price"], []),
            EvalCase("greeting", "Say hi", [], ["hi"]),
        ],
        blocked_tools=["save_order"],
    )


@pytest.mark.parametrize(
    "yaml_text",
    [
        "cases: []\n",
        "cases:\n  - name: price\n    expect_tools: [lookup_price]\n",
        "cases:\n  - name: price\n    prompt: Hi\n    expect_tool: [lookup_price]\n",
        "cases:\n  - name: price\n    prompt: Hi\n",
        "cases:\n  - name: price\n    prompt: Hi\n    expect_tools: lookup_price\n",
    ],
    ids=["no cases", "no prompt", "misspelled key", "checks nothing", "not a list"],
)
def test_load_eval_suite_rejects_bad_shapes(tmp_path: Path, yaml_text: str) -> None:
    """A malformed evals.yaml fails at load instead of running a meaningless case."""
    eval_file = tmp_path / "evals.yaml"
    eval_file.write_text(yaml_text, encoding="utf-8")

    with pytest.raises(ValueError):
        load_eval_suite(eval_file)


def test_run_suite_passes_when_tool_called_and_text_found(tmp_path: Path) -> None:
    """A case passes when the expected tool ran and the reply has the text, any case."""
    responses = [_tool_call("lookup_price", {"item": "Matcha"}), _reply("MATCHA $12.")]

    results, _ = _evaluate(tmp_path, responses, EvalSuite([_price_case()], []))

    assert results[0].passed is True
    assert results[0].failures == []
    assert results[0].tools_called == ["lookup_price"]
    assert results[0].reply == "MATCHA $12."


def test_run_suite_reports_every_missed_check(tmp_path: Path) -> None:
    """A reply that skips the tool and the text fails with one reason per check."""
    responses = [_reply("I am not sure.")]

    results, _ = _evaluate(tmp_path, responses, EvalSuite([_price_case()], []))

    assert results[0].passed is False
    assert results[0].failures == [
        "never called lookup_price",
        "reply missing 'matcha'",
    ]
    assert results[0].tools_called == []


def test_run_suite_blocks_data_changing_tools(tmp_path: Path) -> None:
    """A blocked tool keeps its schema but never runs, and calling it fails the case."""
    SAVED_ORDERS.clear()
    case = EvalCase("order", "Order matcha", [], ["matcha"])
    suite = EvalSuite([case], blocked_tools=["save_order"])
    responses = [_tool_call("save_order", {"item": "matcha"}), _reply("Ordered.")]

    results, fake_ollama = _evaluate(tmp_path, responses, suite)

    assert SAVED_ORDERS == []
    assert results[0].failures == [
        "called blocked tool save_order",
        "reply missing 'matcha'",
    ]
    schemas = fake_ollama.received_tools[0]
    tool_names = [tool["function"]["name"] for tool in schemas]
    assert tool_names == ["lookup_price", "save_order"]
    order_schema = schemas[1]["function"]["parameters"]
    assert order_schema["required"] == ["item"]
    assert "blocked" in fake_ollama.received_messages[1][-1]["content"]


def test_run_suite_runs_each_case_in_a_new_session(tmp_path: Path) -> None:
    """The second case's prompt carries no history from the first case."""
    cases = [_price_case(name="first"), _price_case(name="second")]
    responses = [
        _tool_call("lookup_price", {"item": "Matcha"}),
        _reply("Matcha is $12."),
        _tool_call("lookup_price", {"item": "Matcha"}),
        _reply("Matcha is $12."),
    ]

    results, fake_ollama = _evaluate(tmp_path, responses, EvalSuite(cases, []))

    assert [result.passed for result in results] == [True, True]
    second_case_prompt = fake_ollama.received_messages[2]
    assert [message["role"] for message in second_case_prompt] == ["system", "user"]


def test_run_suite_rejects_unknown_tool_names(tmp_path: Path) -> None:
    """A misspelled tool name in a suite fails before any model call."""
    suite = EvalSuite([_price_case(expect_tools=["lookup_prize"])], [])

    with pytest.raises(ValueError):
        _evaluate(tmp_path, [], suite)
