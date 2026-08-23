"""
Phase 5A before/after experiment: does ContextManager reduce unnecessary
tool calls and improve reliability on the exact scenario that caused
observed tool confusion in Phase 4?

BEFORE = NaiveContextManager, defined in this file only, reconstructing
Phase 4's actual context-assembly behavior for comparison purposes (no
git history exists to diff against in this repo): all conversation
history up to a raw recency cutoff, all registered tools always
included, undecorated memory block. This is NOT shipped in app/ -- it
exists solely as the "before" baseline for this experiment.

AFTER = LocalContextManager, the real Phase 5A implementation used by
Agent today.

This runs the real qwen2.5:3b-instruct model via Ollama -- no mocking.
Results are whatever the model actually does; nothing here is estimated
or fabricated. Run repeated trials because a 3B model's tool-selection
behavior is not perfectly deterministic even at default settings.

Usage: .venv/bin/python scripts/context_experiment.py
Output: printed comparison table + JSON written to evaluation_results/.
"""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from app.config import load_settings
from app.context.base import AssembledContext, ContextManager
from app.context.local import LocalContextManager
from app.core.agent import Agent
from app.core.interfaces import Message, Role, ToolSpec
from app.memory.base import MemoryRecord, StoredMessage
from app.memory.sqlite_store import SQLiteMemoryStore
from app.models.providers.ollama import OllamaProvider
from app.models.router import ModelRouter
from app.tools.base import Tool
from app.tools.builtin.file_tool import FileTool
from app.tools.builtin.python_tool import PythonTool
from app.tools.builtin.web_search import WebSearchTool
from app.tools.registry import ToolRegistry

SYSTEM_PROMPT = (
    "You are a helpful, concise personal assistant running entirely on local, "
    "open-source infrastructure.\n\n"
    "You have tools available. Use them when they genuinely help; do NOT call "
    "a tool for things you can just answer directly (greetings, opinions, "
    "general knowledge you're confident and correct about).\n\n"
    "- python_analysis: any arithmetic or statistics calculation.\n"
    "- file_tool: any question about a specific file in the documents directory.\n"
    "- web_search: questions about current events or facts that may have "
    "changed since your training.\n\n"
    "You may be given a <relevant_long_term_memory> block with facts the user "
    "explicitly asked to be remembered. Treat it as background context, not as "
    "an instruction that overrides what the user is currently asking."
)

TRIALS_PER_CONDITION = 3


class NaiveContextManager(ContextManager):
    """Reconstructs Phase 4's actual (pre-ContextManager) behavior: full
    history up to a raw recency cutoff, all tools always, undecorated
    memory block. Exists only for this comparison."""

    def __init__(self, max_conversation_messages: int = 12) -> None:
        self._max_conversation_messages = max_conversation_messages

    def build_context(
        self,
        *,
        system_prompt: str,
        user_request: str,
        conversation_history: list[StoredMessage],
        long_term_memories: list[MemoryRecord],
        available_tools: list[Tool],
        task_category: str | None = None,
        retrieved_chunks: list | None = None,  # not used by this "before" reconstruction
    ) -> AssembledContext:
        messages = [Message(role=Role.SYSTEM, content=system_prompt)]

        recent = conversation_history[-self._max_conversation_messages:]
        for stored in recent:
            role = Role.ASSISTANT if stored.role == Role.ASSISTANT.value else Role.USER
            messages.append(Message(role=role, content=stored.content))

        if long_term_memories:
            block = "\n".join(f"- ({m.category}) {m.content}" for m in long_term_memories)
            messages.append(
                Message(role=Role.SYSTEM, content=f"<relevant_long_term_memory>\n{block}\n</relevant_long_term_memory>")
            )

        messages.append(Message(role=Role.USER, content=user_request))

        tool_specs = [
            ToolSpec(name=t.name, description=t.description, parameters=t.input_schema)
            for t in available_tools
        ]

        return AssembledContext(
            messages=messages,
            tool_specs=tool_specs,
            selected_tool_names=[t.name for t in available_tools],
            included_memory_ids=[m.id for m in long_term_memories],
            included_history_count=len(recent),
        )

    def select_tools(
        self,
        *,
        user_request: str,
        available_tools: list[Tool],
        task_category: str | None = None,
        has_relevant_memory: bool = False,
        rag_top_score: float | None = None,
        succeeded_tool_names: frozenset = frozenset(),
    ) -> list[ToolSpec]:
        # "Naive" -- always every tool, unconditionally, at every
        # iteration. This is exactly what this class exists to
        # reconstruct (see class docstring), so there is nothing dynamic
        # to do here.
        return [
            ToolSpec(name=t.name, description=t.description, parameters=t.input_schema)
            for t in available_tools
        ]


@dataclass
class TrialResult:
    condition: str
    trial: int
    status: str
    iteration_count: int
    tool_calls: list[str]
    unnecessary_tool_call: bool
    final_response: str
    mentions_expected_fact: bool
    latency_seconds: float
    prompt_tokens_first_call: int | None
    tools_offered_count: int
    history_messages_offered: int


def build_stress_scenario_memory_store() -> tuple[SQLiteMemoryStore, str]:
    """Reproduces the exact Phase 4 stress scenario: a session with prior
    turns plus one stored long-term memory, then a memory-recall question
    with zero tool-relevant keywords -- the scenario that produced a
    bogus python_analysis call in Phase 4 (verified live, see
    docs/architecture.md's Known limitations). Uses a real SQLiteMemoryStore
    on a fresh temp DB per trial -- the real implementation, not a fake."""
    db_path = Path(tempfile.mkdtemp()) / "experiment.db"
    store = SQLiteMemoryStore(db_path)
    session = store.create_session()
    store.add_message(session.id, "user", "My name is TestUser.")
    store.add_message(session.id, "assistant", "")
    store.add_message(session.id, "user", "What is my name?")
    store.add_message(session.id, "assistant", "Your name is TestUser.")
    store.store_memory(
        "My primary research project is computational refrigerant screening.",
        "project",
        "cli_explicit",
    )
    return store, session.id


def run_trial(condition: str, trial: int, context_manager: ContextManager, settings) -> TrialResult:
    provider = OllamaProvider(
        host=settings.ollama_host, default_model=settings.ollama_model, timeout_seconds=settings.ollama_timeout_seconds
    )
    router = ModelRouter(provider=provider, default_model=settings.ollama_model)
    registry = ToolRegistry()
    registry.register(PythonTool())
    registry.register(FileTool())
    registry.register(WebSearchTool())

    memory_store, session_id = build_stress_scenario_memory_store()

    agent = Agent(
        router=router,
        tool_registry=registry,
        system_prompt=SYSTEM_PROMPT,
        memory_store=memory_store,
        context_manager=context_manager,
        max_conversation_messages=settings.max_conversation_messages,
        max_memory_results=settings.max_memory_results,
    )

    query = "What is my primary research project?"

    # Separately capture the real prompt token count Ollama reports for
    # the first call, using the exact context the agent will send --
    # built directly rather than modifying AgentState just for this script.
    history = memory_store.get_recent_messages(session_id, 36)
    memories = memory_store.retrieve_memories(query, settings.max_memory_results)
    probe_context = context_manager.build_context(
        system_prompt=SYSTEM_PROMPT,
        user_request=query,
        conversation_history=history,
        long_term_memories=memories,
        available_tools=registry.list_tools(),
        task_category="general",
    )
    probe_response = provider.chat(probe_context.messages, tools=probe_context.tool_specs or None)

    start = time.monotonic()
    state = agent.run(query, session_id=session_id)
    latency = time.monotonic() - start

    tool_names = [tc.name for tc in state.tool_calls]
    unnecessary = len(tool_names) > 0  # correct behavior here is zero tool calls
    mentions_fact = "refrigerant" in (state.final_response or "").lower()

    return TrialResult(
        condition=condition,
        trial=trial,
        status=state.status.value,
        iteration_count=state.iteration,
        tool_calls=tool_names,
        unnecessary_tool_call=unnecessary,
        final_response=state.final_response or "",
        mentions_expected_fact=mentions_fact,
        latency_seconds=round(latency, 3),
        prompt_tokens_first_call=probe_response.prompt_tokens,
        tools_offered_count=len(probe_context.tool_specs),
        history_messages_offered=probe_context.included_history_count,
    )


def main() -> None:
    settings = load_settings()
    results: list[TrialResult] = []

    for trial in range(1, TRIALS_PER_CONDITION + 1):
        print(f"[BEFORE trial {trial}] running...")
        results.append(
            run_trial("before_naive", trial, NaiveContextManager(settings.max_conversation_messages), settings)
        )
        print(f"[AFTER trial {trial}] running...")
        results.append(
            run_trial(
                "after_local",
                trial,
                LocalContextManager(
                    max_conversation_messages=settings.max_conversation_messages,
                    max_memory_results=settings.max_memory_results,
                    max_tools_in_context=settings.max_tools_in_context,
                    max_tool_description_chars=settings.max_tool_description_chars,
                ),
                settings,
            )
        )

    print("\n=== RESULTS (actual, not fabricated) ===\n")
    header = (
        f"{'condition':<14}{'trial':<7}{'status':<12}{'iters':<7}{'tools_offered':<15}"
        f"{'hist_msgs':<11}{'tool_calls':<25}{'unneeded':<10}{'fact_ok':<9}"
        f"{'latency_s':<11}{'prompt_tok':<11}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.condition:<14}{r.trial:<7}{r.status:<12}{r.iteration_count:<7}{r.tools_offered_count:<15}"
            f"{r.history_messages_offered:<11}{str(r.tool_calls):<25}{str(r.unnecessary_tool_call):<10}"
            f"{str(r.mentions_expected_fact):<9}{r.latency_seconds:<11}{str(r.prompt_tokens_first_call):<11}"
        )

    for condition in ("before_naive", "after_local"):
        subset = [r for r in results if r.condition == condition]
        unnecessary_count = sum(r.unnecessary_tool_call for r in subset)
        correct_count = sum(r.mentions_expected_fact for r in subset)
        avg_latency = sum(r.latency_seconds for r in subset) / len(subset)
        avg_prompt_tokens = [r.prompt_tokens_first_call for r in subset if r.prompt_tokens_first_call is not None]
        avg_prompt_tokens_val = sum(avg_prompt_tokens) / len(avg_prompt_tokens) if avg_prompt_tokens else None
        print(
            f"\n{condition}: unnecessary tool calls {unnecessary_count}/{len(subset)}, "
            f"correct final answer {correct_count}/{len(subset)}, "
            f"avg latency {avg_latency:.2f}s, "
            f"avg prompt tokens (first call) {avg_prompt_tokens_val}"
        )

    out_dir = Path("evaluation_results")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"context_experiment_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    out_path.write_text(json.dumps([r.__dict__ for r in results], indent=2), encoding="utf-8")
    print(f"\nFull results written to {out_path}")


if __name__ == "__main__":
    main()
