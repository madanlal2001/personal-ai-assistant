"""
Agent: the explicit, provider-neutral execution loop.

Dependency direction (enforced by construction, not just convention):

    Agent -> ModelRouter -> LLMProvider -> (concrete provider, e.g. OllamaProvider)
    Agent -> ToolRegistry -> Tool -> (concrete tool)
    Agent -> MemoryStore -> (concrete store, e.g. SQLiteMemoryStore)
    Agent -> ExecutionLogger -> (concrete logger, e.g. SQLiteExecutionLogger)
    Agent -> ContextManager -> (concrete manager, e.g. LocalContextManager)
    Agent -> Retriever -> (concrete retriever, e.g. LocalRetriever)

The Agent never instantiates a provider, tool, memory store, logger,
context manager, or retriever itself, and never touches sqlite3, FAISS,
sentence-transformers, or provider-specific JSON directly -- it only
ever sees the provider-neutral types defined in app.core.interfaces,
app.memory.base, app.logs.base, app.context.base, and app.rag.base.

`retriever` is optional (default None), the same pattern as
`memory_store`/`execution_logger`: RAG is one independent capability
among several (Tools, Memory, RAG, Model), not something the rest of the
Agent depends on existing. With no retriever configured, Agent behaves
exactly as in Phase 5A.

`memory_store` and `execution_logger` are both optional (default None).
With neither configured, Agent behaves exactly as in Phase 2/3: no
persistence, no cross-turn context. `context_manager` is NOT optional in
the same sense -- if not supplied, Agent constructs a default
LocalContextManager itself, because context assembly always has to
happen one way or another (there's no "no context manager" mode, only a
default one).

Per run:
  1. ModelRouter classifies the request once (category is a pure
     function of the request text and doesn't change across tool-call
     iterations, so this used to be called once per iteration for no
     reason -- see Phase 5A history for why that changed).
  2. ContextManager assembles the prompt: system instructions, a
     relevance-selected slice of conversation history, relevance-ranked
     long-term memory in its own clearly-labeled block, the current
     request, and a relevance-filtered tool list (see app.context.local
     for why: a concrete Phase 4 observation that dumping full history +
     memory + all tool schemas into one prompt made a 3B model pick the
     wrong tool, confirmed NOT to be a message-construction bug). The
     tool list for iteration 1 comes from this same assembly; from
     iteration 2 onward it's recomputed via ContextManager.select_tools()
     using which tools have actually succeeded so far (V1.1 corrective
     pass -- see app.context.local module docstring).
  3. The provider is called with that assembled context.
  4. If the response carries no tool_calls, its content is normally the
     final answer and the loop stops -- UNLESS no tool was executed
     anywhere in this run AND the response text claims tool use that
     didn't happen (see _claims_unverified_tool_use), in which case run()
     appends one corrective system message and takes exactly one more
     iteration before accepting a final answer (V1.1; see
     _UNVERIFIED_TOOL_CLAIM_PATTERNS below for why and what).
  5. Otherwise, each requested tool call is executed via ToolRegistry,
     and its result is appended to the message history as a Role.TOOL
     message, then the loop goes back to step 3 (same provider/model,
     since routing doesn't change mid-run).

MAX_ITERATIONS hard-caps the loop so a model that keeps requesting tools
can never run the agent forever.

Before any tool executes, its arguments are validated against the tool's
own input_schema (see app.tools.validation). Invalid arguments never
reach a tool's execute() -- they come back as a structured failure the
model can see and correct, the same as any other tool error.

When `memory_store` and a `session_id` are provided, run() additionally:
  - fetches a candidate pool of recent conversation turns for
    ContextManager to select from (see _CONVERSATION_CANDIDATE_MULTIPLIER);
  - retrieves relevance-ranked long-term memories (deterministic
    keyword/recency match in SQLiteMemoryStore, no embeddings);
  - persists the user request and final assistant response back to the
    session once the run completes.

When `retriever` is provided, run() also calls `retriever.retrieve()`
every time (cheap: one small local embedding call + a FAISS search over
a personal-scale index -- measured, see docs/architecture.md) and passes
whatever comes back to ContextManager. This is deliberately NOT gated by
a second keyword heuristic guessing "is this a document question" --
LocalRetriever's own relevance threshold already does that job
semantically, via the embedding similarity score itself, which is more
robust than keyword matching for exactly the kind of question RAG exists
to answer. An irrelevant request (arithmetic, small talk) simply
retrieves nothing above threshold and contributes no context.

An explicit "remember ..." trigger is handled deterministically before
any LLM call, and before ContextManager is even invoked -- see
_maybe_handle_remember_trigger. The model itself never decides what to
save; only this fixed pattern and the CLI's /memory command can write to
long-term memory. As of V1.2, both of these writes are classified (see
app.memory.classifier) into structured metadata (user identity,
relationship, etc.) attached to the same MemoryRecord.

V1.2 also adds _maybe_handle_identity_query, checked right after the
remember trigger and before ContextManager/the LLM: a narrow set of
identity/relationship questions ("what is my name", "who am I", "who is
my friend", "who is <Name>") are resolved directly from that structured
memory when it actually contains the answer -- see
app.memory.identity.resolve_identity_query. This exists because the
LLM was found to conflate the user's own stored identity with an
unrelated question about someone else (e.g. "My name is Arjun" being
read as answering "what is my friend's name?") when both were only
ever unstructured prose in the same context block; deterministically
resolving these specific, high-confidence shapes removes the ambiguity
at the source instead of asking a 3B model to reason it out. Anything
this doesn't confidently resolve (including genuinely unknown people)
returns None and falls through to the normal path unchanged -- this is
not a broader "answer questions about people" feature.

All memory/logging calls are wrapped so a database failure degrades to
"no persistence this turn", never a crashed or wrong answer -- see
_safe_call.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone

from app.context.base import ContextManager
from app.context.local import (
    DEFAULT_MAX_CONVERSATION_MESSAGES,
    DEFAULT_MAX_MEMORY_RESULTS,
    DEFAULT_MAX_RAG_CHUNKS,
    DEFAULT_MAX_TOOL_DESCRIPTION_CHARS,
    DEFAULT_MAX_TOOLS_IN_CONTEXT,
    LocalContextManager,
)
from app.core.interfaces import Message, Role, ToolCall
from app.core.state import AgentState, AgentStatus, ToolExecutionRecord
from app.logs.base import AgentRunRecord, ExecutionLogger, ToolExecutionLogRecord
from app.memory.base import MemoryStore
from app.memory.classifier import classify_memory_facts
from app.memory.identity import resolve_identity_query
from app.models.base import ModelProviderError
from app.models.router import ModelRouter
from app.rag.base import Retriever
from app.tools.base import ToolResult
from app.tools.registry import ToolNotFoundError, ToolRegistry
from app.tools.validation import validate_arguments

logger = logging.getLogger(__name__)

DEFAULT_MAX_ITERATIONS = 5
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."

# Defense-in-depth cap on what a single tool result contributes to the
# model context, regardless of what an individual tool already does for
# its own output size. Tools should already stay well under this; this
# is a hard backstop, not the primary truncation mechanism.
DEFAULT_MAX_TOOL_RESULT_CHARS = 6000

# Conversation candidate pool fetched from MemoryStore is larger than
# max_conversation_messages, so LocalContextManager has real older
# messages to consider for relevance, not just whatever the raw recency
# cutoff would have kept anyway. Capped so a very long session doesn't
# make every request fetch unboundedly much history.
_CONVERSATION_CANDIDATE_MULTIPLIER = 3
_CONVERSATION_CANDIDATE_CEILING = 60

# Deterministic, non-LLM trigger for explicit long-term memory writes.
# "Remember [that] <fact>" only -- deliberately narrow so this can never
# be mistaken for the model deciding to save something on its own.
_REMEMBER_PATTERN = re.compile(r"^remember(?: that)?\s+(.+)$", re.IGNORECASE)

# V1.1: narrow, evidence-based patterns for a final answer claiming tool
# use that did not happen -- drawn directly from an observed failure
# (a2_direct_reasoning_antonym, docs/evaluation.md): actual_tools=[], yet
# the final answer referenced "web search results" that were never
# generated. This is intentionally narrow (specific claim phrasings, not
# a broad "mentions searching" match) and is only ever consulted when
# state.tool_calls is empty for the whole run -- see
# _claims_unverified_tool_use and its call site in run(). If any tool
# (web_search or otherwise) actually executed this run, these patterns
# are never even checked.
_UNVERIFIED_TOOL_CLAIM_PATTERNS = (
    re.compile(r"\bi searched\b", re.IGNORECASE),
    re.compile(r"\bi(?:'ve| have)? looked up\b", re.IGNORECASE),
    re.compile(r"\baccording to my search\b", re.IGNORECASE),
    re.compile(r"\bweb search results?\b", re.IGNORECASE),
    re.compile(r"\bmy search (?:results?|found|shows?)\b", re.IGNORECASE),
    re.compile(r"\bafter searching\b", re.IGNORECASE),
    re.compile(r"\bbased on (?:my|the) (?:web )?search\b", re.IGNORECASE),
    # Claims of acting on the computer (the laptop tool). Seen with
    # qwen2.5:7b: "turn the sound down a little" -> "Sure, I've adjusted
    # the volume" with no tool call at all.
    re.compile(r"\bi(?:'ve| have)\s+(?:now\s+|just\s+)?(?:opened|launched|started|adjusted|set|turned|changed|"
               r"locked|muted|unmuted|ran|run|executed|lowered|raised|increased|decreased)\b", re.IGNORECASE),
    re.compile(r"\b(?:volume|sound|screen|app|folder|file|website|script)\s+(?:has|have)\s+been\s+"
               r"(?:opened|launched|adjusted|set|turned|changed|locked|muted|run|executed|lowered|raised)\b", re.IGNORECASE),
)

_CORRECTIVE_NOTICE = (
    "Correction: no tool was executed during this turn. Your previous "
    "response claimed you searched, looked something up, used search "
    "results, or did something on the computer, but no tool call actually "
    "occurred. If the user asked for an action and a tool can do it, call "
    "the tool now. Otherwise provide a corrected final answer that does not "
    "claim any tool, search, action or external lookup was performed: "
    "answer directly from what you already know, or say plainly that you "
    "can't do it or don't have enough information."
)


_EMPTY_RESPONSE_MESSAGE = (
    "The model returned an empty answer, even after a second try. Please ask "
    "again in different words, or type /new to start a fresh conversation."
)


def _claims_unverified_tool_use(text: str) -> bool:
    return any(p.search(text) for p in _UNVERIFIED_TOOL_CLAIM_PATTERNS)


class Agent:
    def __init__(
        self,
        router: ModelRouter,
        tool_registry: ToolRegistry,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        memory_store: MemoryStore | None = None,
        execution_logger: ExecutionLogger | None = None,
        context_manager: ContextManager | None = None,
        retriever: Retriever | None = None,
        max_conversation_messages: int = DEFAULT_MAX_CONVERSATION_MESSAGES,
        max_memory_results: int = DEFAULT_MAX_MEMORY_RESULTS,
        max_tools_in_context: int = DEFAULT_MAX_TOOLS_IN_CONTEXT,
        max_tool_description_chars: int = DEFAULT_MAX_TOOL_DESCRIPTION_CHARS,
        max_tool_result_chars: int = DEFAULT_MAX_TOOL_RESULT_CHARS,
        max_rag_chunks: int = DEFAULT_MAX_RAG_CHUNKS,
        background_provider: Callable[[str], str] | None = None,
    ) -> None:
        self._router = router
        self._tool_registry = tool_registry
        self._system_prompt = system_prompt
        self._max_iterations = max_iterations
        self._memory_store = memory_store
        self._execution_logger = execution_logger
        self._retriever = retriever
        self._max_conversation_messages = max_conversation_messages
        self._max_memory_results = max_memory_results
        self._max_tool_result_chars = max_tool_result_chars
        self._max_rag_chunks = max_rag_chunks
        # Optional: returns framed background text for a request (the diary
        # of earlier conversations). Failures are logged, never fatal.
        self._background_provider = background_provider
        self._context_manager = context_manager or LocalContextManager(
            max_conversation_messages=max_conversation_messages,
            max_memory_results=max_memory_results,
            max_tools_in_context=max_tools_in_context,
            max_tool_description_chars=max_tool_description_chars,
            max_rag_chunks=max_rag_chunks,
        )

    def run(self, user_request: str, session_id: str | None = None) -> AgentState:
        run_id = uuid.uuid4().hex
        run_start = time.monotonic()

        remember_state = self._maybe_handle_remember_trigger(user_request)
        if remember_state is not None:
            return self._finalize(remember_state, run_id, run_start, session_id)

        identity_state = self._maybe_handle_identity_query(user_request)
        if identity_state is not None:
            return self._finalize(identity_state, run_id, run_start, session_id)

        decision = self._router.route(user_request, [])
        context, retrieval_latency_seconds = self._assemble_context(user_request, session_id, decision.category.value)

        state = AgentState(request=user_request, messages=context.messages)
        state.selected_model = decision.model
        state.selected_provider = type(decision.provider).__name__
        state.task_category = decision.category.value
        state.selected_tool_names = context.selected_tool_names
        state.included_memory_ids = context.included_memory_ids
        state.included_chunk_ids = context.included_chunk_ids
        state.included_history_count = context.included_history_count
        state.retrieval_latency_seconds = retrieval_latency_seconds

        tool_specs = context.tool_specs
        corrected_unverified_claim = False
        retried_empty_response = False
        prompt_length = len(context.messages)

        while state.iteration < self._max_iterations:
            state.iteration += 1

            if state.iteration > 1:
                # Dynamic tool availability (V1.1 corrective pass): what
                # was offered for iteration 1 was computed before any
                # tool had executed. Recompute now that state.tool_results
                # reflects what actually happened -- e.g. a calculation
                # tool withheld until a file-reading tool actually
                # returned real data (see app.context.local module
                # docstring, i2_multi_step_min_then_multiply).
                succeeded_tool_names = frozenset(
                    tr.tool_call.name for tr in state.tool_results if tr.success
                )
                tool_specs = self._context_manager.select_tools(
                    user_request=user_request,
                    available_tools=self._tool_registry.list_tools(),
                    task_category=state.task_category,
                    has_relevant_memory=bool(state.included_memory_ids),
                    rag_top_score=context.rag_top_score,
                    succeeded_tool_names=succeeded_tool_names,
                )

            try:
                response = decision.provider.chat(
                    state.messages, model=decision.model, tools=tool_specs or None
                )
            except ModelProviderError as exc:
                logger.error("provider failure on iteration %d: %s", state.iteration, exc)
                state.errors.append(str(exc))
                state.status = AgentStatus.ERROR
                state.final_response = "The assistant could not complete this request due to a provider error."
                return self._finalize(state, run_id, run_start, session_id)

            if not response.tool_calls and not response.content.strip():
                # Observed with qwen2.5:7b: given a long conversation it
                # wrote a tool call Ollama could not parse and silently
                # dropped, leaving no text and no call. The same prompt
                # fails the same way every time, so retry once WITHOUT the
                # conversation history, keeping any tool results so far.
                if not retried_empty_response:
                    retried_empty_response = True
                    logger.warning("empty model response; retrying once without conversation history")
                    fresh, _ = self._assemble_context(user_request, None, decision.category.value)
                    state.messages = fresh.messages + state.messages[prompt_length:]
                    prompt_length = len(fresh.messages)
                    state.included_history_count = 0
                    continue
                state.errors.append("model returned an empty response twice")
                state.status = AgentStatus.ERROR
                state.final_response = _EMPTY_RESPONSE_MESSAGE
                return self._finalize(state, run_id, run_start, session_id)

            if not response.tool_calls:
                if (
                    not state.tool_calls  # no tool executed anywhere in this run
                    and not corrected_unverified_claim
                    and _claims_unverified_tool_use(response.content)
                ):
                    # Bounded, one-shot correction (see module docstring
                    # and _UNVERIFIED_TOOL_CLAIM_PATTERNS): the flawed
                    # response is kept in the internal message trace for
                    # continuity but never surfaces as final_response, so
                    # the user never sees the false claim. Not a rewrite
                    # of the model's words -- a fresh regeneration with
                    # explicit corrective context.
                    corrected_unverified_claim = True
                    logger.warning("unverified tool-use claim detected with no tool executed; correcting once")
                    state.messages.append(Message(role=Role.ASSISTANT, content=response.content))
                    state.messages.append(Message(role=Role.SYSTEM, content=_CORRECTIVE_NOTICE))
                    continue

                state.messages.append(Message(role=Role.ASSISTANT, content=response.content))
                state.final_response = response.content
                state.status = AgentStatus.SUCCESS
                return self._finalize(state, run_id, run_start, session_id)

            state.messages.append(
                Message(role=Role.ASSISTANT, content=response.content, tool_calls=response.tool_calls)
            )

            for tool_call in response.tool_calls:
                state.tool_calls.append(tool_call)
                record = self._execute_tool_call(tool_call)
                state.tool_results.append(record)
                logger.info(
                    "tool executed: name=%s success=%s arguments=%s",
                    tool_call.name,
                    record.success,
                    tool_call.arguments,
                )
                self._log_tool_execution(run_id, tool_call, record)

                content = record.result_content
                if len(content) > self._max_tool_result_chars:
                    content = content[: self._max_tool_result_chars] + "...[truncated by agent]"

                state.messages.append(
                    Message(
                        role=Role.TOOL,
                        content=content,
                        name=tool_call.name,
                        tool_call_id=tool_call.id,
                    )
                )
                if not record.success:
                    state.errors.append(record.error or f"tool '{tool_call.name}' execution failed")

        state.status = AgentStatus.MAX_ITERATIONS_REACHED
        state.errors.append(f"Maximum iterations ({self._max_iterations}) reached without a final answer.")
        state.final_response = "I was unable to complete this request within the allotted number of steps."
        return self._finalize(state, run_id, run_start, session_id)

    # -- context assembly ---------------------------------------------------

    def _assemble_context(self, user_request: str, session_id: str | None, task_category: str):
        history = []
        if self._memory_store is not None and session_id is not None:
            candidate_limit = min(
                self._max_conversation_messages * _CONVERSATION_CANDIDATE_MULTIPLIER,
                _CONVERSATION_CANDIDATE_CEILING,
            )
            history = (
                self._safe_call(
                    "get_recent_messages", self._memory_store.get_recent_messages, session_id, candidate_limit
                )
                or []
            )

        memories = []
        if self._memory_store is not None:
            memories = (
                self._safe_call(
                    "retrieve_memories", self._memory_store.retrieve_memories, user_request, self._max_memory_results
                )
                or []
            )

        retrieved_chunks = []
        retrieval_latency_seconds = None
        if self._retriever is not None:
            retrieval_start = time.monotonic()
            retrieved_chunks = (
                self._safe_call("retrieve", self._retriever.retrieve, user_request, self._max_rag_chunks) or []
            )
            retrieval_latency_seconds = round(time.monotonic() - retrieval_start, 4)

        background = ""
        if self._background_provider is not None:
            background = self._safe_call("background", self._background_provider, user_request) or ""

        context = self._context_manager.build_context(
            system_prompt=self._system_prompt,
            user_request=user_request,
            conversation_history=history,
            long_term_memories=memories,
            available_tools=self._tool_registry.list_tools(),
            task_category=task_category,
            retrieved_chunks=retrieved_chunks,
            background=background,
        )
        return context, retrieval_latency_seconds

    def _maybe_handle_remember_trigger(self, user_request: str) -> AgentState | None:
        if self._memory_store is None:
            return None
        match = _REMEMBER_PATTERN.match(user_request.strip())
        if not match:
            return None
        fact = match.group(1).strip().rstrip(".")
        if not fact:
            return None

        # V1.2.1: a compound statement ("your name is X, my name is Y,
        # my friend name is Z.") splits into independently-classified
        # clauses -- each becomes its own MemoryRecord, e.g.
        # ASSISTANT_IDENTITY + USER_IDENTITY + RELATIONSHIP from one
        # trigger, instead of one unclassifiable blob. A single-clause
        # fact is a one-item list here, identical to V1.2 behavior.
        stored_contents: list[str] = []
        for clause in classify_memory_facts(fact):
            stored = self._safe_call(
                "store_memory",
                self._memory_store.store_memory,
                clause.content,
                clause.classified.category_label,
                "nl_trigger",
                memory_type=clause.classified.memory_type,
                structured_data=clause.classified.structured_data,
            )
            if stored is not None:
                stored_contents.append(clause.content)

        if not stored_contents:
            return None  # storage failed -- fall through to the normal LLM path instead of a false confirmation

        state = AgentState(
            request=user_request,
            messages=[
                Message(role=Role.SYSTEM, content=self._system_prompt),
                Message(role=Role.USER, content=user_request),
            ],
        )
        state.final_response = "Got it -- I'll remember: " + "; ".join(stored_contents)
        state.status = AgentStatus.SUCCESS
        return state

    def _maybe_handle_identity_query(self, user_request: str) -> AgentState | None:
        if self._memory_store is None:
            return None
        answer = self._safe_call("resolve_identity_query", resolve_identity_query, user_request, self._memory_store)
        if answer is None:
            return None

        state = AgentState(
            request=user_request,
            messages=[
                Message(role=Role.SYSTEM, content=self._system_prompt),
                Message(role=Role.USER, content=user_request),
            ],
        )
        state.final_response = answer
        state.status = AgentStatus.SUCCESS
        return state

    # -- finalization: persistence + logging ------------------------------

    def _finalize(self, state: AgentState, run_id: str, run_start: float, session_id: str | None) -> AgentState:
        if self._memory_store is not None and session_id is not None:
            self._safe_call("add_message(user)", self._memory_store.add_message, session_id, "user", state.request)
            if state.final_response:
                self._safe_call(
                    "add_message(assistant)",
                    self._memory_store.add_message,
                    session_id,
                    "assistant",
                    state.final_response,
                )

        if self._execution_logger is not None:
            record = AgentRunRecord(
                run_id=run_id,
                session_id=session_id,
                timestamp=datetime.now(timezone.utc).isoformat(),
                user_request=state.request,
                selected_model=state.selected_model,
                task_category=state.task_category,
                status=state.status.value,
                iteration_count=state.iteration,
                duration_seconds=round(time.monotonic() - run_start, 4),
                tool_call_count=len(state.tool_calls),
                errors=list(state.errors),
            )
            self._safe_call("log_run", self._execution_logger.log_run, record)

        return state

    def _log_tool_execution(self, run_id: str, tool_call: ToolCall, record: ToolExecutionRecord) -> None:
        if self._execution_logger is None:
            return
        log_record = ToolExecutionLogRecord(
            run_id=run_id,
            tool_name=tool_call.name,
            arguments=tool_call.arguments,
            success=record.success,
            duration_seconds=record.metadata.get("execution_seconds", 0.0) if record.metadata else 0.0,
            output_size=len(record.result_content or ""),
            error=record.error,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self._safe_call("log_tool_execution", self._execution_logger.log_tool_execution, log_record)

    @staticmethod
    def _safe_call(description, fn, *args, **kwargs):
        # Memory/logging are best-effort: a DB failure should degrade to
        # "no persistence this turn," never crash the agent or corrupt
        # the answer already produced. See docs/security.md.
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            logger.warning("memory/logging operation '%s' failed: %s", description, exc)
            return None

    # -- tools -------------------------------------------------------------

    def _execute_tool_call(self, tool_call: ToolCall) -> ToolExecutionRecord:
        try:
            tool = self._tool_registry.get(tool_call.name)
        except ToolNotFoundError:
            return ToolExecutionRecord(
                tool_call=tool_call,
                result_content=f"Error: tool '{tool_call.name}' is not registered.",
                success=False,
                error=f"unknown tool: {tool_call.name}",
            )

        validation_errors = validate_arguments(tool.input_schema, tool_call.arguments)
        if validation_errors:
            message = f"invalid arguments for tool '{tool_call.name}': " + "; ".join(validation_errors)
            logger.warning(message)
            return ToolExecutionRecord(
                tool_call=tool_call,
                result_content=f"Error: {message}",
                success=False,
                error=message,
            )

        try:
            result: ToolResult = tool.execute(tool_call.arguments)
        except Exception as exc:
            # Tool implementations are varied and can fail in ways we can't
            # enumerate in advance (bad args, IO errors, etc.) -- this is a
            # trust boundary the agent must survive, not a bug to prevent.
            logger.warning("tool '%s' raised during execution: %s", tool_call.name, exc)
            return ToolExecutionRecord(
                tool_call=tool_call,
                result_content=f"Error: tool '{tool_call.name}' raised an exception: {exc}",
                success=False,
                error=str(exc),
            )

        if not result.success:
            return ToolExecutionRecord(
                tool_call=tool_call,
                result_content=result.output or (result.error or "tool reported failure"),
                success=False,
                error=result.error,
                metadata=result.metadata,
            )

        return ToolExecutionRecord(
            tool_call=tool_call, result_content=result.output, success=True, metadata=result.metadata
        )
