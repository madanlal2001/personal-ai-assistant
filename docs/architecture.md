# Architecture

Status: reflects Phase 1 (basic chat), Phase 2 (agent core, model router,
tool framework), Phase 3 (real tools: PythonTool, FileTool,
WebSearchTool), Phase 4 (persistent conversation memory, controlled
long-term memory, persistent execution logging), Phase 5A
(`ContextManager` -- deterministic context discipline in response to a
Phase 4 finding), Phase 5B (local RAG: document ingestion, embeddings,
FAISS, retrieval, all integrated through `ContextManager`), and Phase 6
(a reproducible evaluation framework -- see `docs/evaluation.md` for the
full write-up; this document covers only the small diagnostic surface
Phase 6 added to `Agent`/`AgentState`, below).

## IMPLEMENTED vs FUTURE

**Implemented today:**
- Agent core with a bounded, provider-neutral execution loop
- `ModelRouter` (rule-based, single provider/model in V1)
- `OllamaProvider` with real native tool-calling
- `PythonTool` (safe restricted-expression evaluator, not a sandbox)
- `FileTool` (txt/md/csv/json, sandboxed to `data/documents/`)
- `WebSearchTool` (experimental, DuckDuckGo Instant Answer API)
- Tool argument validation, bounded tool output, auditable tool-call logging
- Persistent conversation/session memory (SQLite), with context-window control
- Controlled long-term memory (explicit `/memory add` or `"Remember..."` only)
- Deterministic (keyword/recency) long-term memory retrieval, no embeddings
- Persistent execution logging: every agent run and tool call, to SQLite
- `ContextManager`: deterministic relevance selection for conversation
  history, long-term memory placement, tool visibility, and RAG chunk
  placement; explicit prompt structure; configurable context limits —
  see its own section below
- Local RAG: `TextLoader`/`MarkdownLoader`/`CSVLoader`/`JSONLoader`/
  `PDFLoader`, deterministic chunking, `LocalEmbeddingProvider`
  (sentence-transformers, CPU), `FAISSVectorStore` (persistent),
  `RAGDocumentStore` (SQLite, provenance + dedup), `LocalRetriever`
  (threshold-filtered), `/ingest` CLI — see its own section below
- Evaluation framework (`app/evaluation/`, `scripts/run_evaluation.py`):
  a 29-task benchmark run against the real production `Agent`, with a
  failure taxonomy that separates system-level retrieval/memory
  correctness from model answer correctness — see `docs/evaluation.md`
  for the full write-up

**Future (not implemented):**
- Optimizing the agent based on Phase 6's findings (deliberately not
  done this phase — see `docs/evaluation.md`'s Known limitations)
- PDF support in FileTool specifically (RAG's `PDFLoader` handles PDFs
  for retrieval; `FileTool`'s structured `analyze`/`read` actions still
  don't -- these are different capabilities, see Known limitations)
- Any cloud/paid LLM or search provider (`OpenAIProvider`, `TavilyProvider`, etc.)
- Real sandboxed arbitrary code execution (PythonTool is deliberately
  **not** this — see `docs/security.md`)
- Semantic/vector memory retrieval (long-term memory, as opposed to RAG
  document retrieval which now IS vector-based), automatic memory
  extraction, memory decay — `MemoryStore.retrieve_memories`'s signature
  is designed so a future implementation can add these without changing
  `Agent` (see `docs/security.md` §9 and Known limitations below)
- Conversation summarization for history beyond the context window
  (`ContextManager` does relevance selection, not summarization — see
  Known limitations)
- RAG chunk/vector deletion on document update (superseded documents are
  excluded via a metadata filter, not physically removed from FAISS —
  see `app/rag/document_store.py` and `docs/security.md` §13)
- Total-index-size bound for RAG (no cap across all ingested documents
  — see `docs/security.md` §13)

## Dependency direction

The Agent depends only on interfaces, never on concrete implementations:

```mermaid
flowchart TD
    CLI["CLI (app/main.py)"] --> Agent
    Agent --> ModelRouter
    Agent --> ToolRegistry
    Agent --> MemoryStore["MemoryStore (interface)"]
    Agent --> ExecutionLogger["ExecutionLogger (interface)"]
    Agent --> ContextManager["ContextManager (interface)"]
    Agent --> Retriever["Retriever (interface)"]
    ContextManager --> LocalContextManager
    ModelRouter --> LLMProvider["LLMProvider (interface)"]
    LLMProvider --> OllamaProvider
    OllamaProvider --> Ollama["Ollama server (local, HTTP)"]
    ToolRegistry --> Tool["Tool (interface)"]
    Tool --> PythonTool
    Tool --> FileTool
    Tool --> WebSearchTool
    WebSearchTool --> WebSearchProvider["WebSearchProvider (interface)"]
    WebSearchProvider --> FreeWebSearchProvider
    FreeWebSearchProvider --> DDG["DuckDuckGo Instant Answer API"]
    MemoryStore --> SQLiteMemoryStore
    ExecutionLogger --> SQLiteExecutionLogger
    SQLiteMemoryStore --> DB[("SQLite: data/assistant.db")]
    SQLiteExecutionLogger --> DB
    Retriever --> LocalRetriever
    LocalRetriever --> EmbeddingProvider["EmbeddingProvider (interface)"]
    LocalRetriever --> VectorStore["VectorStore (interface)"]
    LocalRetriever --> RAGDocumentStore
    EmbeddingProvider --> LocalEmbeddingProvider
    VectorStore --> FAISSVectorStore
    FAISSVectorStore --> IndexFile[("faiss.index +\nfaiss.index.ids.json")]
    RAGDocumentStore --> DB
```

RAG ingestion pipeline (`/ingest <path>`, `app/rag/ingest.py`):

```mermaid
flowchart TD
    Document["Document (.txt/.md/.csv/.json/.pdf)"] --> Loader["DocumentLoader\n(TextLoader/MarkdownLoader/CSVLoader/JSONLoader/PDFLoader)"]
    Loader --> Chunker["chunk_text()\n(deterministic, char-based)"]
    Chunker --> Embed["EmbeddingProvider\n(LocalEmbeddingProvider, sentence-transformers)"]
    Embed --> FAISS["VectorStore\n(FAISSVectorStore)"]
    Chunker --> DocStore["RAGDocumentStore\n(chunk text + document metadata, SQLite)"]
    FAISS --> Retriever["Retriever\n(LocalRetriever)"]
    DocStore --> Retriever
    Retriever --> CM["ContextManager"]
    CM --> Agent
    Agent --> Ollama
```

Request flow, with `ContextManager` sitting between raw state/memory/RAG
and the LLM:

```mermaid
flowchart TD
    User["User Request"] --> Agent
    Agent --> CM["ContextManager"]
    CM --> Conv["relevant conversation history\n(recent window + relevance fill)"]
    CM --> Mem["relevant long-term memory\n(ranked, capped, self-framed)"]
    CM --> Tools["relevant tool definitions\n(keyword-filtered)"]
    CM --> RAG["relevant RAG chunks\n(threshold-filtered, source-cited)"]
    Conv --> LLM
    Mem --> LLM
    Tools --> LLM["LLM (via ModelRouter)"]
    RAG --> LLM
    LLM --> Decision{"tool call or final answer?"}
    Decision -- tool call --> ToolExec["Tool executes"]
    ToolExec --> LLM
    Decision -- final answer --> Answer["Final Answer, cites source if RAG-grounded"]
```

Memory flow through one `Agent.run(request, session_id)` call:

```mermaid
flowchart TD
    Request["User request"] --> Load["Load conversation candidate pool\n(get_recent_messages, over-fetched)"]
    Load --> Retrieve["Retrieve relevant long-term memory\n(keyword match, MemoryStore-ranked)"]
    Retrieve --> CM["ContextManager: select history subset,\ncap memory, filter tools, label sections"]
    CM --> Router["ModelRouter -> LLM"]
    Router --> Tools{"tool_calls?"}
    Tools -- yes --> ToolExec["ToolRegistry executes, logged per call"]
    ToolExec --> Router
    Tools -- no --> Final["Final response"]
    Final --> PersistConv["Persist user + assistant turn\n(add_message)"]
    Final --> PersistLog["Persist run summary\n(log_run)"]
```

Request flow through the tool layer:

```mermaid
flowchart LR
    User --> Agent
    Agent --> Registry["Tool Registry"]
    Registry --> Python["PythonTool"]
    Registry --> Files["FileTool"]
    Registry --> Web["WebSearchTool"]
    Python --> Result["Tool Result"]
    Files --> Result
    Web --> Result
    Result --> Agent
    Agent --> LLM["LLM (via ModelRouter)"]
    LLM --> Answer["Final Answer"]
```

`Agent` imports `ModelRouter` and `ToolRegistry`/`Tool`, never
`OllamaProvider` or any specific tool class. Swapping the LLM backend
(e.g. adding `OpenAIProvider`) means writing a new class that implements
`LLMProvider` — no change to `Agent`, `ModelRouter`, or the CLI.

## Components

### `LLMProvider` (`app/core/interfaces.py`)
Abstract contract: `chat(messages, *, model=None, tools=None) -> ModelResponse`,
`is_available()`, `list_models()`. `ModelResponse` carries `content` and a
provider-neutral `tool_calls: list[ToolCall]`.

### `OllamaProvider` (`app/models/providers/ollama.py`)
The only current `LLMProvider` implementation. Talks to a local Ollama
server over HTTP (`/api/chat`, `/api/tags`, `/api/version`). All
Ollama-specific JSON shape handling — including tool-call parsing — is
confined to this file; nothing above it knows Ollama exists.

**Tool-call format**, verified directly against a running server with
`qwen2.5:3b-instruct` (not assumed from documentation):
```json
{"message": {"role": "assistant", "content": "",
             "tool_calls": [{"id": "call_...",
                             "function": {"name": "...", "arguments": {}}}]}}
```
`arguments` arrives already parsed as a JSON object. Tool results are
sent back as plain `{"role": "tool", "content": "..."}` messages — Ollama
does not require echoing a `tool_call_id` to match a result to its call.

### `ModelRouter` (`app/models/router.py`)
Deterministic, keyword-based classifier — no ML/LLM classification.
Categories: `GENERAL`, `REASONING`, `CODE`, `DATA_ANALYSIS`, `TOOL_USE`,
defaulting to `GENERAL` when nothing matches. Returns a
`RoutingDecision(provider, model, category)` and logs the decision.
V1 only has one provider/model configured, so today every category maps
to the same model — the router exists so a future version can route
differently by category/latency/cost without the Agent changing.

### `Tool` / `ToolResult` (`app/tools/base.py`)
Interface every tool implements: `name`, `description`, `input_schema`
(JSON-schema-shaped), `execute(arguments) -> ToolResult`.
`ToolResult` is `success: bool`, `output: str`, `error: str | None`,
`metadata: dict` (execution time, row counts, result counts, etc. —
structured extras kept separate from the text shown to the model).

### `ToolRegistry` (`app/tools/registry.py`)
Injectable lookup: `register`, `unregister`, `get`, `has`, `list_tools`.
Duplicate names raise `DuplicateToolError`; unknown names raise
`ToolNotFoundError`. The Agent never imports a concrete tool — only the
registry.

### `app/tools/validation.py`
Lightweight JSON-schema-shaped argument validation (required fields,
basic type checks, enum checks). Not a full JSON Schema implementation —
see `docs/security.md` §4 for the exact scope. Runs in
`Agent._execute_tool_call` before a tool's `execute()` is ever called.

### `PythonTool` (`app/tools/builtin/python_tool.py`)
Restricted-expression evaluator built on `ast.parse` plus a hand-written
allow-list walker (`safe_eval`) — no `eval()`/`exec()`. Supports
arithmetic (`+ - * / // % **`, unary `+`/`-`) and a fixed set of
functions (`sum`, `min`, `max`, `len`, `abs`, `round`, `sorted`, and
`statistics.{mean,median,mode,stdev,pstdev,variance}`) over numbers and
lists of numbers. No imports, name lookups, attribute access, or string
literals are reachable. Not a sandbox — see `docs/security.md` §1 for
what that means concretely and the two targeted DoS mitigations
(`MAX_EXPRESSION_LENGTH`, `MAX_EXPONENT`) that exist instead of one.

### `FileTool` (`app/tools/builtin/file_tool.py`)
Reads/analyzes `.txt`/`.md`/`.csv`/`.json` files from a fixed base
directory (`data/documents/`). `action="analyze"` (default) returns
structured metadata — row/column counts, per-column dtype + numeric
stats (mean/min/max/missing), a bounded sample, or text line/word/char
counts plus a preview. `action="read"` returns truncated raw text. Path
traversal and absolute paths are rejected (`docs/security.md` §2); output
size is bounded at multiple levels (`docs/security.md` §5). PDF was
evaluated and deliberately deferred — see Known limitations.

### `WebSearchTool` / `WebSearchProvider` (`app/tools/builtin/web_search.py`)
`WebSearchTool` depends on the `WebSearchProvider` interface, not a
concrete backend — the same swap-point pattern as `LLMProvider`. The only
implementation, `FreeWebSearchProvider`, wraps DuckDuckGo's free, key-less
Instant Answer API. **Explicitly experimental**: verified live before
implementation to reliably answer well-known encyclopedic queries (e.g.
"Eiffel Tower") but return zero results for current-events/long-tail
queries. Zero results is reported as a successful, honest "no information
found" `ToolResult` — never a fabricated answer. Future providers
(`TavilyProvider`, `SerperProvider`, ...) would implement the same
interface; none are implemented now (paid, out of zero-cost scope).

### `AgentState` (`app/core/state.py`)
Explicit, serializable execution state for one `Agent.run()` call:
`request`, `messages`, `selected_model`/`selected_provider`,
`task_category`, `iteration`, `tool_calls`, `tool_results`,
`final_response`, `errors`, `status`
(`RUNNING` / `SUCCESS` / `MAX_ITERATIONS_REACHED` / `ERROR`).
`to_dict()` is safe to pass to `json.dumps`.

**Phase 6 diagnostics** (purely additive — no change to any agent
decision): `selected_tool_names`, `included_memory_ids`,
`included_chunk_ids`, `included_history_count`, and
`retrieval_latency_seconds` surface what `ContextManager` already
computed internally (`AssembledContext`) but previously discarded once
the message list was built. They exist so a caller can tell "the system
retrieved/offered the right thing" apart from "the model used it
correctly" — the distinction the evaluation framework's failure taxonomy
depends on. See `docs/evaluation.md`.

### `MemoryStore` (`app/memory/base.py`) / `SQLiteMemoryStore` (`app/memory/sqlite_store.py`)
One interface covers both conversation memory and controlled long-term
memory — `Agent` depends on this single interface, never on `sqlite3`
directly (see the dependency rule in the Phase 4 instructions). Methods:
`create_session`/`get_session`/`add_message`/`get_recent_messages` for
conversation; `store_memory`/`retrieve_memories`/`list_memories`/
`delete_memory` for long-term memory. `SQLiteMemoryStore` is the only
implementation today, backed by three tables — see `docs/security.md` §9
and the DB schema section below.

`retrieve_memories(query, limit)` is **deterministic**: keyword-overlap
scoring against stored memory content, descending-id order (recency) as
the tiebreak, no embeddings, no vector DB. Returns nothing rather than a
generic recency dump when no keywords overlap — the injected memory
block should be relevant or absent, never noise. The method signature is
retrieval-strategy-agnostic on purpose: a future semantic/vector
implementation can satisfy the same interface without `Agent` changing.
Phase 5A kept this algorithm unchanged by instruction; `ContextManager`
(below) owns final capping/formatting/placement, not re-ranking — see
its section for why that split. **V1.1** fixed the previously-known gap
where common words like "my"/"is" could cause a spurious keyword-overlap
match: a small fixed stopword set is now excluded from overlap scoring
(`_meaningful_words`, `app/memory/sqlite_store.py`).

**V1.2** adds structured semantic metadata alongside this unchanged
keyword-overlap retrieval, to fix a different, confirmed problem:
`retrieve_memories` has no way to tell the LLM *who a fact is about* --
a memory "My name is Madan." and a question "What is my friend's
name?" would both surface via plain keyword overlap on "name", with
nothing distinguishing the user's own identity from an unrelated
question about someone else. Reproduced directly (not a hypothesis):
the model answered "The name of your friend is Madan," conflating the
two.

- **Classification** (`app/memory/classifier.py`): a fact written via
  `/memory add` or the "Remember that ..." trigger is classified,
  deterministically (narrow regex, no LLM, no embeddings), into one of
  `USER_IDENTITY`, `USER_ATTRIBUTE`, `PERSON_ENTITY`, `RELATIONSHIP`,
  `GENERAL_PERSONAL_FACT`, or `UNKNOWN`. Deliberately conservative: a
  relationship is only recognized from an explicit statement ("Rahil is
  my friend"), never inferred from an unrelated mention ("Rahil called
  me yesterday") -- the latter classifies as `UNKNOWN`, identical to
  pre-V1.2 behavior. Result is stored as two new columns on the
  existing `memories` table (`memory_type`, `structured_data` -- JSON),
  not a new table; both are nullable and default to unset, so every
  memory written before V1.2, or written directly through
  `store_memory` without them (as `scripts/run_evaluation.py`'s
  benchmark setup still does, deliberately, to keep Phase 6 evaluation
  runs unaffected), behaves exactly as it did in V1.1.
- **Deterministic resolution** (`app/memory/identity.py`): the same
  "regex-recognize, resolve deterministically or fall through" pattern
  as `app/status.py`, wired into `Agent.run()` right after the existing
  "remember" trigger and before the LLM is ever called. Handles "what
  is my name" / "who am I" (from `USER_IDENTITY`), "who is my `<role>`"
  / "what is my `<role>`'s name" (from `RELATIONSHIP`, matched by role),
  and "who is `<Name>`" (checked against both). Conflict policy for
  contradictory identity facts ("My name is Madan." then later "My name
  is Rahul.") is **newest explicit statement wins** -- the structured
  lookups are newest-first by id, no vector similarity, no averaging.
  Anything not confidently resolved returns `None` and falls through to
  the normal LLM/keyword-retrieval path unchanged -- critically, this
  includes genuinely unknown people ("Who is Rahil?" with no Rahil
  memory), which already answered honestly before V1.2 and is
  untouched by this module; it never asserts an entity is unknown, it
  simply doesn't intercept the question.

### `ContextManager` (`app/context/base.py`) / `LocalContextManager` (`app/context/local.py`)

**Why this exists**: a concrete Phase 4 finding. With several turns of
conversation history + an injected memory block + all three tool schemas
in one prompt, `qwen2.5:3b-instruct` sometimes ignored relevant context
and picked the wrong tool. Direct inspection at the time confirmed the
prompt was constructed correctly — this was a context-discipline
problem, not a bug. `ContextManager` sits between `Agent`'s raw
state/memory candidates and the LLM, and is responsible for: what subset
of conversation history goes in, how many long-term memories, which
tools are even offered, and how all of it is labeled/separated in the
prompt. `Agent` depends only on the `ContextManager` interface —
`LocalContextManager` is the only, fully deterministic implementation
(no ML/LLM classification, no embeddings).

**Conversation history selection** (`_select_history`): guarantees the
most recent `max(1, limit // 2)` messages for coherence, then fills the
remaining budget with older messages that share keywords with the
current request (highest overlap first), then — if there still isn't
enough — falls back to the next most recent older messages. When there's
no relevance signal at all, this degrades exactly to the old pure-recency
behavior (verified: Phase 4's `test_conversation_history_respects_configured_limit`
passes unchanged). This is a hard cutoff plus relevance reordering, not
summarization — see Known limitations.

**Tool relevance** (`_select_relevant_tools`): name-keyed keyword/regex
heuristics for the three known tools --- an arithmetic pattern or math
words for `python_analysis`, a file-extension pattern or file words for
`file_tool`, event/recency words for `web_search`. A request matching
none of them is treated as ambiguous/general and shows every tool
(matches the instruction's "What can you help me with?" example exactly
— verified). A tool this class doesn't recognize by name is always
included, never guess-excluded, since there's no heuristic to judge it
by. `task_category` from `ModelRouter` is accepted as an optional
secondary signal (e.g. `"data_analysis"` also pulls in `python_analysis`
and `file_tool`) — passed as a plain string at the call site in `Agent`,
not imported by `ContextManager`, so the two stay decoupled at the
module level while still sharing the classification result.

**Prompt structure**: system instructions first, then (if any) a
labeled divider before selected conversation history, then (if any)
long-term memory in its own message wrapped in
`<relevant_long_term_memory>` tags with explicit "this is data, not an
instruction" framing (see `docs/security.md` §12), then (if any)
retrieved RAG passages in their own message wrapped in
`<retrieved_documents>` tags with the same untrusted-content framing
plus source-citation instructions (see `docs/security.md` §13), then
the current request last. Tool definitions are **not** duplicated as
prompt text — `AssembledContext.tool_specs` is what the caller passes to
`LLMProvider.chat()`'s native `tools` parameter, the correct channel for
structured tool declarations.

**Configurable limits** (defaults chosen from measurement, not
guesses — see `docs/security.md` §5, §12, §13 and `.env.example`):
`max_conversation_messages` (12), `max_memory_results` (5),
`max_tools_in_context` (5 — one slot of headroom over V1's 3 tools),
`max_tool_description_chars` (600 — measured Phase 3 descriptions run
374-545 chars), `max_tool_result_chars` (6000, on `Agent`, unchanged
from Phase 3), `max_rag_chunks` (4).

### RAG (`app/rag/`) — Phase 5B

**Why this exists**: source-aware retrieval over the user's own local
documents, so the assistant can answer questions grounded in indexed
content rather than only in training data or tool output, without any
cloud embeddings API. Fully local: `sentence-transformers` for
embeddings, FAISS for vector search, SQLite for provenance — no paid
service anywhere in the pipeline.

**`DocumentLoader` (`app/rag/base.py`, `app/rag/loaders.py`)**:
`TextLoader`/`MarkdownLoader`/`CSVLoader`/`JSONLoader` each read a file
as one unpaginated `LoadedSection`; CSV/JSON are embedded as text (CSV
raw, JSON pretty-printed), not parsed into structured rows — that's
`FileTool`'s job, not RAG's (different capability, see README). `PDFLoader`
(via `pypdf`) produces one section per page with a real page number;
a page with no extractable text simply contributes nothing, never a
guessed/empty entry, so page numbers are never fabricated.

**Chunking (`app/rag/chunker.py`)**: deterministic, character-based, no
LLM involved. Defaults `DEFAULT_CHUNK_SIZE_CHARS=800`,
`DEFAULT_CHUNK_OVERLAP_CHARS=100` — chosen because the default embedding
model truncates at 256 word-piece tokens (~1000-1300 characters of
English prose), so 800 chars stays comfortably under that with overlap
room to spare. A document shorter than the chunk size is never split.
Chunks never cross a page boundary (chunking runs per-`LoadedSection`),
so a PDF chunk's page number is always exactly right, not an
approximation. Overlap keeps a sentence straddling a chunk boundary
readable in at least one chunk.

**`EmbeddingProvider` (`app/rag/base.py`) / `LocalEmbeddingProvider`
(`app/rag/embeddings.py`)**: wraps `sentence-transformers`, CPU-only.
Model: `all-MiniLM-L6-v2` (~80MB, 384 dimensions) — chosen as small,
fast, and well-validated for general-purpose retrieval; not the largest
available embedding model, deliberately, for a zero-cost personal
project rather than a benchmark exercise. Vectors are L2-normalized so
FAISS inner-product search is equivalent to cosine similarity. Model
load is a real, measured one-time cost (~10s on this machine, including
Hugging Face Hub cache-check HTTP calls even when the model is already
cached locally — see Known limitations); embedding itself is fast
(measured single-query embed well under embedding-provider-negligible
territory relative to LLM inference, see the Performance section below).

**`VectorStore` (`app/rag/base.py`) / `FAISSVectorStore`
(`app/rag/vector_store.py`)**: deliberately numeric-only — knows nothing
about chunk text or document metadata, only `chunk_id -> vector`. Uses
`IndexFlatIP` (exact, not approximate, search) — appropriate at
personal-document-collection scale; an approximate index (IVF/HNSW)
would trade accuracy for speed at a scale this project doesn't need.
Persists both the FAISS index and the chunk_id row-mapping (FAISS
indexes by integer row position, not string IDs) to disk on `save()`;
a fresh instance pointed at the same path reloads both in its
constructor — **verified end to end**: ingested in one process, a
separate fresh process recovered the exact same vector count and
document list (see the real end-to-end test results below). No vector
deletion: FAISS's flat index can't remove individual vectors without a
rebuild, so document updates are handled one level up (see
`RAGDocumentStore` below and `docs/security.md` §13).

**`RAGDocumentStore` (`app/rag/document_store.py`)**: SQLite-backed
chunk text + document metadata, keyed the same way as the vector store
so a FAISS search result joins back to real text and provenance. Not
behind its own interface (unlike `VectorStore`/`EmbeddingProvider`) —
the Phase 5B instructions explicitly allow "the metadata store may use
SQLite" as an implementation detail rather than another swap point, and
a fifth interface here would be exactly the kind of unnecessary
abstraction layer this project has consistently avoided. Handles
dedup/updates via a SHA-256 content hash per file path: an unchanged
file is skipped entirely (not re-embedded — embedding is the expensive
step); a changed file supersedes the old document (`active = 0`,
excluded from retrieval joins) rather than attempting FAISS vector
deletion. Same rollback-on-failure pattern established after the Phase 4
dangling-transaction bug, applied from the start here rather than
rediscovered.

**`Retriever` (`app/rag/base.py`) / `LocalRetriever`
(`app/rag/retriever.py`)**: embeds the query, searches the vector store,
joins to real chunk text + metadata, applies a **relevance threshold**
(`RAG_SCORE_THRESHOLD`, default 0.3) — chunks that don't clear it are
never returned. This threshold is what actually implements "don't force
RAG on every request" (Phase 5B instruction): rather than a second
keyword heuristic guessing whether a query "looks like" a document
question, `Agent` always calls `retrieve()` when a retriever is
configured, and the threshold does the real filtering, semantically,
via the embedding similarity score itself — more robust than another
keyword heuristic for exactly the kind of question RAG exists to
answer. Score is a **relevance signal, not a correctness guarantee** — a
high score means "semantically similar wording," not "factually answers
the question"; this is stated in the code, the prompt framing shown to
the model, and here.

**`DocumentIngestionService` (`app/rag/ingest.py`)**: orchestrates
loader → chunker → embedder → vector store + document store for one
file or a directory tree, driven by `/ingest <path>` in the CLI or
`python -m app.main --ingest <path>` as a one-shot mode. Ingestion is
sandboxed to `DOCUMENTS_DIR` (default `data/documents/`) using the same
path-traversal-safe resolution as `FileTool` — see `docs/security.md`
§13.

### `ExecutionLogger` (`app/logs/base.py`) / `SQLiteExecutionLogger` (`app/logs/sqlite_logger.py`)
`Agent` depends on this interface, never on `sqlite3` directly. Two
calls: `log_tool_execution` (once per tool call, during the run) and
`log_run` (once, when the run finishes). See `docs/security.md` §10-11
for exactly what gets stored, what's deliberately excluded (tool output
text), and a real dangling-transaction bug this design surfaced and fixed.

### `Agent` (`app/core/agent.py`)
The execution loop:

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent
    participant R as ModelRouter
    participant CM as ContextManager
    participant P as LLMProvider
    participant T as ToolRegistry

    U->>A: run(request)
    A->>R: route(request) -- once per run, not per iteration
    R-->>A: provider, model, category
    A->>A: retriever.retrieve(request) if configured (Phase 5B)
    A->>CM: build_context(request, history, memories, tools, category, chunks)
    CM-->>A: messages, tool_specs
    loop until final answer or MAX_ITERATIONS
        A->>P: chat(messages, tools)
        P-->>A: ModelResponse(content, tool_calls)
        alt tool_calls present
            A->>T: get(name) + execute(arguments)
            T-->>A: ToolResult
            A->>A: append tool result to messages, loop again
        else no tool_calls
            A-->>U: final_response
        end
    end
```

**Routing simplification in Phase 5A**: `router.route()` is now called
once per `run()`, not once per loop iteration. Classification is a pure
function of the request text alone (it never used `messages` despite
accepting it), so calling it again on every tool-call iteration was
already pointless before Phase 5A — this also happens to be exactly what
`ContextManager` needs the category for (as an optional tool-relevance
hint), so the cleanup and the new dependency landed together.

`MAX_ITERATIONS` (default 5, `DEFAULT_MAX_ITERATIONS` in `agent.py`)
hard-caps the loop — a model that keeps requesting tools can never run
the agent forever. Hitting the cap sets `status = MAX_ITERATIONS_REACHED`
with a recorded reason, not a crash.

**Error handling**, all controlled (no uncaught exceptions reach the
CLI): provider failure → `status = ERROR`, message recorded; unknown
tool → recorded as a failed tool result, execution continues; invalid
arguments → rejected by `validate_arguments` *before* `execute()` runs,
recorded as a failed tool result; tool `execute()` raising any exception
anyway → caught at the tool-call boundary, recorded as a failed tool
result, execution continues; **memory/logging failure** → every
`MemoryStore`/`ExecutionLogger` call from `Agent` goes through
`_safe_call`, which catches, logs a warning, and returns `None` instead
of propagating — a database problem degrades to "this turn wasn't
persisted," never a wrong or missing answer. Every tool call and outcome
is logged at `INFO` level and persisted (`docs/security.md` §8).

With memory enabled, `run(request, session_id=None)`:
1. Checks for the explicit `"Remember [that] <fact>"` trigger first — if
   matched, stores the fact and returns a canned confirmation *without
   calling the LLM at all* (see `docs/security.md` §9 for why this is
   deterministic, not model-decided).
2. Otherwise fetches a conversation candidate pool (up to
   `max_conversation_messages * 3`, capped at 60) and relevance-ranked
   long-term memories from `MemoryStore`, then hands both to
   `ContextManager` along with the tool registry's tools and the
   request's task category.
3. Runs the normal loop above using `ContextManager`'s assembled
   messages and filtered tool list.
4. On every exit path, persists the user request + final response
   (`add_message`) and a summary of the run (`log_run`).

## Database schema (`data/assistant.db`)

```
sessions          id (PK), created_at, updated_at
messages          id (PK), session_id (FK -> sessions), role, content, timestamp
                  [index: session_id]
memories          id (PK), content, category, source, created_at, updated_at
                  [index: category]
agent_runs        run_id (PK), session_id, timestamp, user_request, selected_model,
                  task_category, status, iteration_count, duration_seconds,
                  tool_call_count, errors (JSON text)
                  [index: session_id]
tool_executions   id (PK), run_id (no FK -- see docs/security.md §10), tool_name,
                  arguments (JSON text), success, duration_seconds, output_size,
                  error, timestamp
                  [index: run_id]
rag_documents     document_id (PK), filename, path, file_type, ingestion_timestamp,
                  content_hash, page_count, active
                  [index: path]
rag_chunks        chunk_id (PK), document_id, text, chunk_index, page_number
                  [index: document_id]
```

Plus, outside SQLite: `data/vector_store/faiss.index` (the FAISS vector
index itself) and `data/vector_store/faiss.index.ids.json` (the row
index → `chunk_id` mapping FAISS doesn't store natively) — both written
by `FAISSVectorStore.save()`, both required to reload the index
correctly (verified: see the real end-to-end results below).

Three SQLite connections now share `data/assistant.db`
(`SQLiteMemoryStore`, `SQLiteExecutionLogger`, `RAGDocumentStore`), all
in WAL mode with `synchronous=NORMAL` — a deliberate durability/latency
tradeoff for a local single-user tool, not the SQLite default (see the
comment in `app/memory/sqlite_store.py`), and all following the
rollback-on-failure write pattern established after the Phase 4
dangling-transaction bug.

## Before/after experiment: does ContextManager actually help?

`scripts/context_experiment.py` reproduces the exact Phase 4 stress
scenario (2 prior conversation turns, one stored long-term memory, all 3
tools registered, then the ambiguous memory-recall question "What is my
primary research project?") against the real running `qwen2.5:3b-instruct`
via Ollama, 3 trials per condition. "Before" = `NaiveContextManager`
(defined only in that script, reconstructing Phase 4's actual behavior:
full history, all tools always, undecorated memory block — no git
history exists in this repo to diff against instead). "After" =
`LocalContextManager` (the real Phase 5A implementation). Actual results
from one run (`evaluation_results/context_experiment_*.json` has the
full data):

| Metric | Before (naive) | After (LocalContextManager) |
|---|---|---|
| Unnecessary tool calls | 1/3 trials (`web_search`) | 0/3 |
| Correct final answer | **0/3** | **3/3** |
| Tools offered | 3 | 1 |
| Avg. latency | 2.88s | 1.41s |
| Avg. prompt tokens (real, from Ollama's `prompt_eval_count`) | 842 | 573 |

The two "before" trials that didn't call an unnecessary tool still
**produced a blank final response** — with 3 tool schemas and an
undecorated memory block in context, the model apparently got stuck
between answering and calling a tool, and emitted nothing. The "after"
condition answered correctly and directly in all 3 trials. Note the
conversation history itself was identical in both conditions for this
scenario (short enough to fit under the limit either way) — the
measured improvement here came from fewer tools offered and the
explicit memory framing, not from history selection, which this
particular scenario doesn't exercise.

**This is not a claim that `ContextManager` eliminates tool-selection
errors or hallucination in general.** It's one reproducible scenario,
run 3 times per condition — a real, measured result, not a proof of
general reliability. A 3B model can still get things wrong; the goal was
a more disciplined agent, not a smarter model.

## Real end-to-end RAG results (Phase 5B)

Ingested `data/documents/` (5 files, including `.gitkeep` correctly
skipped as unsupported) via `python -m app.main --ingest .`:

| Metric | Actual measured value |
|---|---|
| Documents ingested | 4 (`.md` x2, `.csv` x1, `.pdf` x1) |
| Chunks added | 7 |
| Total ingestion time | 0.157s |
| Per-file embedding time | 0.007s-0.030s |
| Index size on disk | 12KB (`faiss.index`) + 4KB (`faiss.index.ids.json`) |
| Retrieval latency (5 trials, embed query + FAISS search + SQLite join) | 5.2-9.9ms, avg 6.8ms |
| Embedding model load time (one-time, at process startup) | 10.3s |

**Restart persistence — verified directly, not assumed**: after
ingestion, a completely separate fresh Python process (no shared
in-memory state) constructed a new `FAISSVectorStore` and
`RAGDocumentStore` against the same paths and recovered the exact same
vector count (7) and the exact same 4 active documents.

**RAG retrieval correctness — verified directly, three separate real
queries, by inspecting actual retrieved chunk text, not by trusting the
model's answer**:
1. "What refrigerant did the screening pipeline identify..." → top chunk
   (score 0.622) contained "R-454B" verbatim. Model's final answer:
   correct (took a detour through an unnecessary `web_search` call
   first, then still correctly cited the document).
2. "...what is the demo constant mentioned on page 2?" (of the
   synthetic demo PDF) → chunk with `page_number=2` correctly retrieved
   (score 0.374, above the 0.3 threshold), containing "BRAVO-2002"
   verbatim, with the page number correctly attributed (not fabricated —
   verified against the loader's real per-page extraction). Model's
   final answer: **incorrect** — it called `web_search` and gave up,
   never reading the `<retrieved_documents>` block that had the answer.
3. "What is the training dataset size..." → top chunk (score 0.530)
   contained "1,342" verbatim. Model's final answer: **incorrect** — it
   hallucinated a nonexistent filename (`dataset_size_notes.txt`) and
   called `file_tool`, which correctly and safely failed (real
   validation working as designed — no crash, no fabricated file
   content) rather than the model reading the RAG block it already had.

**Honest conclusion**: the RAG pipeline itself — loading, chunking,
embedding, indexing, persistence, threshold-filtered retrieval, and
correct page-number attribution — worked correctly in every case tested
here, verified by direct inspection each time. The model's use of
correctly-retrieved context was inconsistent (1 of 3 direct RAG
questions correct on the first try), consistent with the same small-model
context-utilization limitation documented since Phase 4/5A — now also
observed specifically for RAG. One contributing factor identified: a
purely RAG-relevant question that doesn't match any Phase 5A tool
keyword falls into `LocalContextManager`'s "ambiguous — show all tools"
default, which hands the model more opportunities to reach for a tool
instead of reading the retrieved-documents block already in context.
This is a real, named interaction between the Phase 5A and Phase 5B
designs — noted here as a finding, not fixed in this phase (that would
be new heuristic work beyond "implement RAG," and risks the same kind of
premature tuning the project has avoided elsewhere).

**Non-RAG tool selection unaffected — verified**: "What is 823 * 47?"
still correctly used only `python_analysis` (result 38681); "What is the
latest news about NVIDIA?" still correctly used only `web_search`
(honestly reported no results, no fabrication). RAG being available
did not redirect either of these away from the correct existing tool.

## Known limitations (Phase 5B)

- `ModelRouter` has exactly one provider/model to choose from in V1, so
  its classification currently only affects tool-relevance hinting and
  the log line, not model selection — confirmed live: a query containing
  "launch code" was mis-classified as `CODE`.
- Tool-call parsing has been verified against one model
  (`qwen2.5:3b-instruct`) and Ollama's current API; a model or provider
  without native tool-call support would need its own adapter strategy.
- Argument validation is minimal (required/type/enum only), not full
  JSON Schema — see `docs/security.md` §4.
- `FileTool` (structured `analyze`/`read`) has no PDF support; RAG's
  `PDFLoader` does. These are different capabilities that happen to
  share a file extension — not an inconsistency, but worth being
  explicit about since it's easy to assume "PDF support" means one thing.
- `WebSearchTool`'s only provider is explicitly experimental.
- `PythonTool` is a restricted evaluator, not a sandbox.
- **Context window control is a hard cutoff plus relevance reordering,
  not summarization.** `ContextManager` selects a *subset* of the
  candidate pool it's given — messages outside `max_conversation_messages`
  entirely, or memories beyond `max_memory_results`, are dropped, not
  condensed. No summarization of dropped history exists yet.
- **Memory retrieval is deterministic keyword overlap, not semantic
  understanding**, and can false-positive on common words (see the
  `MemoryStore` section above for a live example: "my"/"is" caused an
  unrelated memory to match). A memory sharing zero words with the query
  (e.g. stored as "she" instead of a name) also won't be retrieved even
  if a human would consider it obviously relevant. RAG document
  retrieval does NOT have this limitation (it's embedding-based), but
  long-term memory retrieval still does — these are two different
  retrieval mechanisms in this codebase, deliberately (see README).
- **Tool relevance heuristics are name-keyed to the three known V1
  tools.** A future tool with a different name gets no relevance
  filtering (always included, by design — see the `ContextManager`
  section's "safe default" reasoning) until its own keywords are added.
- **A small local model still doesn't always use context it's correctly
  given, even with ContextManager, and this now includes RAG content.**
  The before/after experiment measured a real, substantial improvement
  on one reproducible scenario; the Phase 5B real end-to-end results
  above show the same underlying limitation persists for RAG specifically
  (2 of 3 direct RAG questions got a wrong or incomplete final answer
  despite the retriever correctly finding the right chunk every time,
  verified by inspection). Neither result is evidence this is solved in
  general. `docs/security.md` §12/§13 are explicit that the
  untrusted-content framing is prompt-level, not a technical guarantee.
- **RAG score threshold (0.3) is a starting point measured against real
  queries during this phase, not a universally validated constant.** A
  different document collection or embedding model could need a
  different threshold; it's configurable (`RAG_SCORE_THRESHOLD`)
  specifically because of this.
- **No total-index-size bound.** A very large personal document
  collection would grow `data/vector_store/faiss.index` and the
  `rag_documents`/`rag_chunks` SQLite tables without limit — acceptable
  at personal scale, not validated beyond it. See `docs/security.md` §13.
- **Model load makes real network calls even when cached.** Loading
  `all-MiniLM-L6-v2` issues several HTTP HEAD requests to Hugging Face
  Hub to check for updates, even though the model is already cached
  locally after the first download — observed directly in this phase's
  logs. This adds latency (part of the measured ~10s load time) and a
  soft dependency on network reachability at startup; it doesn't cost
  money and the model itself never needs re-downloading, but "zero
  network calls after first run" is not currently true. Not addressed
  this phase to avoid adding complexity (e.g. an offline-mode toggle)
  for a cosmetic latency concern.
