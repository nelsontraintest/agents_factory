"""Run the core agent loop: call Ollama, execute tools, record traces, save memory."""

from dataclasses import asdict
import json
import logging
from typing import Any

from app.artifact_store import ArtifactStore
from app.builtin_tools import MEMORY_BUILTIN
from app.memory_store import MemoryStore
from app.models import AgentSpec, ToolCallTrace, ToolContext, TurnResult
from app.ollama_client import OllamaClient
from app.tool_registry import ToolRegistry
from app.upload_store import UploadStore

LOGGER = logging.getLogger(__name__)


class AgentRunner:
    """Execute one conversation turn for any loaded AgentSpec."""

    def __init__(
        self,
        ollama_client: OllamaClient,
        memory_store: MemoryStore,
        artifact_store: ArtifactStore,
        upload_store: UploadStore,
        max_tool_steps: int,
        max_history_messages: int,
    ) -> None:
        """Store the shared LLM client, stores, and loop safety limits."""
        self._ollama_client = ollama_client
        self._memory_store = memory_store
        self._artifact_store = artifact_store
        self._upload_store = upload_store
        self._max_tool_steps = max_tool_steps
        self._max_history_messages = max_history_messages

    def run_turn(
        self,
        agent: AgentSpec,
        session_id: str,
        user_message: str,
        model_override: str | None = None,
    ) -> TurnResult:
        """Run one user message through the agent and return reply, traces, and cards."""
        if not user_message.strip():
            raise ValueError("User message cannot be empty.")

        # Step 1: Load the session state so tools can read and update it this turn.
        context = ToolContext(
            agent_id=agent.agent_id,
            session_id=session_id,
            state=self._memory_store.get_state(agent.agent_id, session_id),
            artifacts=self._artifact_store,
            uploads=self._upload_store,
        )
        model_name = model_override or agent.model

        # Step 2: Assemble system prompt (with saved memories) + recent session history.
        messages = self._build_messages(agent, session_id, user_message)

        # Step 3: Loop between the LLM and tools until we get a final text answer.
        reply_text, traces = self._run_tool_loop(
            model_name=model_name,
            messages=messages,
            registry=ToolRegistry(agent.tools),
            context=context,
        )
        cards = self._collect_cards(traces)

        # Step 4: Save the turn, the traces and cards behind the reply, and the state.
        self._memory_store.add_message(agent.agent_id, session_id, "user", user_message)
        self._memory_store.add_message(
            agent.agent_id,
            session_id,
            "assistant",
            reply_text,
            traces=[asdict(trace) for trace in traces],
            cards=cards,
        )
        self._memory_store.save_state(agent.agent_id, session_id, context.state)

        return TurnResult(
            session_id=session_id,
            reply=reply_text,
            traces=traces,
            cards=cards,
            model_used=model_name,
        )

    def _build_messages(
        self,
        agent: AgentSpec,
        session_id: str,
        user_message: str,
    ) -> list[dict[str, Any]]:
        """Combine system instructions, remembered facts, history, and new message."""
        system_text = agent.system_prompt.strip()

        # Inject saved cross-session memories into the system prompt automatically.
        if MEMORY_BUILTIN in agent.builtin_tools:
            memories = self._memory_store.list_memories(agent.agent_id)
            if memories:
                facts = "\n".join(f"- {item['fact']}" for item in memories)
                system_text = (
                    f"{system_text}\n\n"
                    f"Remembered facts about this user from past sessions:\n{facts}"
                )

        history = self._memory_store.get_recent_messages(
            agent_id=agent.agent_id,
            session_id=session_id,
            limit=self._max_history_messages,
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_text}]
        messages.extend(history)
        messages.append({"role": "user", "content": user_message})
        return messages

    def _run_tool_loop(
        self,
        model_name: str,
        messages: list[dict[str, Any]],
        registry: ToolRegistry,
        context: ToolContext,
    ) -> tuple[str, list[ToolCallTrace]]:
        """Call Ollama repeatedly while it requests tools, up to max_tool_steps."""
        tool_schemas = registry.build_ollama_schemas()
        traces: list[ToolCallTrace] = []

        for step in range(self._max_tool_steps):
            assistant_msg = self._ollama_client.chat(
                model=model_name,
                messages=messages,
                tools=tool_schemas or None,
            )
            messages.append(assistant_msg)

            tool_calls = assistant_msg.get("tool_calls") or []
            # If the model did not request any tools, this is the final reply.
            if not tool_calls:
                reply = str(assistant_msg.get("content", "")).strip()
                return reply, traces

            LOGGER.info("Step %d: model requested %d tool(s)", step + 1, len(tool_calls))
            traces.extend(
                self._handle_tool_calls(tool_calls, registry, messages, context)
            )

        # Safety fallback if the model kept calling tools past the step limit.
        fallback = "I hit my tool-step limit before finishing. Please try a simpler ask."
        return fallback, traces

    def _handle_tool_calls(
        self,
        tool_calls: list[dict[str, Any]],
        registry: ToolRegistry,
        messages: list[dict[str, Any]],
        context: ToolContext,
    ) -> list[ToolCallTrace]:
        """Run each requested tool, feed its result to the LLM, and return traces."""
        traces: list[ToolCallTrace] = []
        for call in tool_calls:
            function_info = call.get("function", {})
            tool_name = str(function_info.get("name", ""))
            raw_args = function_info.get("arguments", {})
            arguments = self._parse_arguments(raw_args)

            trace = registry.execute(tool_name, arguments, context)
            traces.append(trace)

            # Append the tool output as a JSON string so Ollama can read it next turn.
            messages.append(
                {
                    "role": "tool",
                    "tool_name": tool_name,
                    "content": json.dumps(trace.result, default=str),
                }
            )
        return traces

    def _parse_arguments(self, raw_args: Any) -> dict[str, Any]:
        """Normalize tool arguments whether Ollama returns a dict or JSON string."""
        if isinstance(raw_args, dict):
            return raw_args
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}

    def _collect_cards(self, traces: list[ToolCallTrace]) -> list[dict[str, Any]]:
        """Pull optional UI card dicts from tool results for rich Playground display."""
        cards: list[dict[str, Any]] = []
        for trace in traces:
            if not isinstance(trace.result, dict):
                continue
            if isinstance(trace.result.get("card"), dict):
                cards.append(trace.result["card"])
            for item in trace.result.get("cards") or []:
                if isinstance(item, dict):
                    cards.append(item)
        return cards
