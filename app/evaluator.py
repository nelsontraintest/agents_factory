"""Run an agent's eval cases through the real AgentRunner and check each turn."""

from dataclasses import dataclass, replace
import functools
from pathlib import Path
import time
from typing import Any, Callable
from uuid import uuid4

from app.agent_runner import AgentRunner
from app.config_loader import load_yaml_file
from app.models import AgentSpec

# Keys evals.yaml may use; anything else is a typo worth failing on.
SUITE_KEYS = {"cases", "blocked_tools"}
CASE_KEYS = {"name", "prompt", "expect_tools", "reply_contains"}

MS_PER_SECOND = 1000


@dataclass
class EvalCase:
    """One prompt for an agent and the checks its turn must pass."""

    name: str
    prompt: str
    expect_tools: list[str]
    reply_contains: list[str]


@dataclass
class EvalSuite:
    """Every case in one agent's evals.yaml, plus the tools blocked while they run."""

    cases: list[EvalCase]
    blocked_tools: list[str]


@dataclass
class EvalResult:
    """The outcome of one case: pass or fail, why, and what the agent did."""

    case_name: str
    passed: bool
    failures: list[str]
    tools_called: list[str]
    reply: str
    duration_ms: int


def load_eval_suite(eval_file: Path) -> EvalSuite:
    """Read evals.yaml into an EvalSuite, failing with a clear message if malformed."""
    raw = load_yaml_file(eval_file)
    where = str(eval_file)
    _reject_unknown_keys(raw, SUITE_KEYS, where)
    raw_cases = raw.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError(f"{where}: 'cases' must be a non-empty list.")

    cases = [_parse_case(item, where) for item in raw_cases]
    blocked_tools = _string_list(raw.get("blocked_tools"), "blocked_tools", where)
    return EvalSuite(cases=cases, blocked_tools=blocked_tools)


class AgentEvaluator:
    """Run eval cases against an agent, each in a new session, and check every turn."""

    def __init__(self, runner: AgentRunner) -> None:
        """Keep the runner whose memory store and artifacts the eval turns use."""
        self._runner = runner

    def run_suite(
        self,
        agent: AgentSpec,
        suite: EvalSuite,
        model_override: str | None = None,
    ) -> list[EvalResult]:
        """Run every case in order and return one EvalResult per case."""
        # Step 1: Catch misspelled tool names before spending time on model calls.
        self._check_tool_names(agent, suite)

        # Step 2: Swap data-changing tools for stand-ins, so evals stay read-only.
        tools = [
            _blocked_stand_in(tool) if tool.__name__ in suite.blocked_tools else tool
            for tool in agent.tools
        ]
        guarded_agent = replace(agent, tools=tools)

        # Step 3: Run each case in its own new session so cases cannot see each other.
        return [
            self._run_case(guarded_agent, case, suite.blocked_tools, model_override)
            for case in suite.cases
        ]

    def _run_case(
        self,
        agent: AgentSpec,
        case: EvalCase,
        blocked_tools: list[str],
        model_override: str | None,
    ) -> EvalResult:
        """Send one case's prompt through the agent and check the turn it produced."""
        session_id = f"eval-{uuid4().hex[:12]}"
        start_time = time.perf_counter()
        try:
            turn = self._runner.run_turn(agent, session_id, case.prompt, model_override)
        except (TimeoutError, RuntimeError) as error:
            # A slow or broken model call fails this case; later cases still run.
            return EvalResult(
                case_name=case.name,
                passed=False,
                failures=[f"turn failed: {error}"],
                tools_called=[],
                reply="",
                duration_ms=_elapsed_ms(start_time),
            )

        tools_called = [trace.tool_name for trace in turn.traces]
        failures = _find_failures(case, tools_called, turn.reply, blocked_tools)
        return EvalResult(
            case_name=case.name,
            passed=not failures,
            failures=failures,
            tools_called=tools_called,
            reply=turn.reply,
            duration_ms=_elapsed_ms(start_time),
        )

    def _check_tool_names(self, agent: AgentSpec, suite: EvalSuite) -> None:
        """Raise ValueError if the suite names a tool the agent does not have."""
        known = {tool.__name__ for tool in agent.tools}
        named = set(suite.blocked_tools)
        for case in suite.cases:
            named.update(case.expect_tools)
        unknown = sorted(named - known)
        if unknown:
            raise ValueError(
                f"Evals for '{agent.agent_id}' name unknown tools {unknown}. "
                f"The agent has: {sorted(known)}."
            )


def _find_failures(
    case: EvalCase,
    tools_called: list[str],
    reply: str,
    blocked_tools: list[str],
) -> list[str]:
    """Return a reason for every check the turn missed; empty means it passed."""
    failures = [
        f"never called {name}" for name in case.expect_tools if name not in tools_called
    ]
    failures += [
        f"called blocked tool {name}" for name in blocked_tools if name in tools_called
    ]
    # Text checks ignore case, so "tokyo" matches "Tokyo".
    failures += [
        f"reply missing '{text}'"
        for text in case.reply_contains
        if text.lower() not in reply.lower()
    ]
    return failures


def _blocked_stand_in(tool: Callable[..., Any]) -> Callable[..., Any]:
    """Return a stand-in for a data-changing tool that writes nothing and says so."""
    message = f"{tool.__name__} is blocked during evals because it changes real data."

    # wraps copies the name and docstring, and inspect.signature follows __wrapped__,
    # so the model sees the same schema. **arguments takes whatever the tool declares.
    @functools.wraps(tool)
    def stand_in(**arguments: Any) -> dict[str, str]:
        return {"error": message}

    return stand_in


def _parse_case(item: Any, file_label: str) -> EvalCase:
    """Parse one raw YAML case into an EvalCase, raising ValueError if malformed."""
    if not isinstance(item, dict):
        raise ValueError(f"{file_label}: each case must be a mapping with a name.")
    where = f"{file_label} case '{item.get('name', '?')}'"
    _reject_unknown_keys(item, CASE_KEYS, where)

    name = item.get("name")
    prompt = item.get("prompt")
    if not isinstance(name, str) or not isinstance(prompt, str):
        raise ValueError(f"{where}: needs text 'name' and 'prompt' fields.")
    if not name.strip() or not prompt.strip():
        raise ValueError(f"{where}: 'name' and 'prompt' cannot be empty.")

    expect_tools = _string_list(item.get("expect_tools"), "expect_tools", where)
    reply_contains = _string_list(item.get("reply_contains"), "reply_contains", where)
    if not expect_tools and not reply_contains:
        raise ValueError(f"{where}: add expect_tools or reply_contains to check.")
    return EvalCase(name.strip(), prompt.strip(), expect_tools, reply_contains)


def _string_list(value: Any, key: str, where: str) -> list[str]:
    """Return an optional YAML list of text items, or raise if it is anything else."""
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{where}: '{key}' must be a list of text, e.g. [tool_name].")
    return value


def _reject_unknown_keys(data: dict[str, Any], allowed: set[str], where: str) -> None:
    """Raise ValueError naming any key outside the allowed set."""
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}, allowed {sorted(allowed)}.")


def _elapsed_ms(start_time: float) -> int:
    """Return whole milliseconds since start_time from time.perf_counter()."""
    return int((time.perf_counter() - start_time) * MS_PER_SECOND)
