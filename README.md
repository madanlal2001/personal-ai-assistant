# Personal AI Assistant

A zero-cost, local-first agentic AI assistant. It runs a local LLM via
Ollama with real tool use (calculation, file analysis, web search,
laptop actions), persistent conversation history, explicit long-term
memory and a diary that grows with every chat, tasks and reminders, and
a fully local retrieval-augmented generation (RAG) pipeline over your own
documents. It can be used from the terminal, a local chat window, or a
small always-on-top bubble that answers questions about the screen with
a local vision model. All of it is backed by a reproducible evaluation
framework, not just anecdotal demos. No OpenAI/Anthropic/Gemini, no cloud
embeddings, no paid APIs anywhere in the pipeline.

## Key Results

Measured on the `qwen2.5:3b-instruct` baseline — local, CPU-only (no
GPU), one complete evaluation run per version. V1.1 is a deterministic
reliability pass on top of the same unchanged benchmark (tool-use
provenance, dynamic tool availability, RAG authority); V1.2 adds
deterministic identity/relationship memory resolution on top of that —
neither is a model or architecture change. See
[Evaluation](#evaluation-phase-6) for the full V1.0→V1.1→V1.2
comparison, methodology, per-metric sample sizes, and the honest
limitations behind these numbers (a single run is one sample, not a
stable rate).

| Metric | Result (V1.2) |
|---|---|
| Automated tests (current) | 663 passing |
| Evaluation benchmark | 29 tasks across 12 categories |
| Tool-selection accuracy | 93.1% |
| Memory retrieval correctness (system-level) | 100% |
| RAG recall@1 | 100% |
| RAG recall@k | 100% |
| RAG source correctness | 100% |
| Crash/timeout rate | 0.0% |
| Avg end-to-end latency | 12.8s |

## Status

Currently implemented:

- **Agent core** — execution loop with model routing, tool use, and
  multi-iteration reasoning.
- **Tools** — `python_analysis` (safe calculation/stats), `file_tool`
  (sandboxed file analysis), `web_search` (experimental, DuckDuckGo).
- **Persistent memory** — conversation history across sessions, plus
  explicit, user-controlled long-term memory (SQLite).
- **Deterministic identity/relationship resolution** — explicit personal
  facts ("My name is X", "X is my friend") are classified (no LLM, no
  embeddings) and structured questions ("who am I", "who is my friend")
  are answered directly from that structure instead of asking a 3B
  model to infer who a name refers to from prose.
- **ContextManager** — deterministic, relevance-based assembly of
  conversation/memory/tool context (no ML classification, no embeddings).
- **Local RAG** — document ingestion (txt/md/csv/json/pdf), local
  embeddings (`sentence-transformers`), FAISS vector search,
  source-cited retrieval.
- **Execution logging** — every agent run and tool call persisted for
  auditability.
- **Reproducible evaluation** — a 29-task benchmark against the real
  production `Agent`, with a system-level vs. model-level correctness
  split and an explicit failure taxonomy.
- **Personal notes (read-only)** — answers from a folder of notes through
  a separate agent with no tools, so notes can't reach web search.
- **Diary** — every chat is summarised into a dated entry that the model
  gets as background; facts and tasks it notices become suggestions that
  are saved only on `/keep`.
- **Tasks, reminders and a daily briefing** — plain-English tasks, a
  deterministic date parser, "what next" ranking, and desktop reminders
  (also when the chat is closed, via a systemd user timer).
- **Laptop control** — open apps, folders, files and websites, find
  files, system and GPU status, volume, screen lock, and user-approved
  scripts, with the safety rules enforced in code.
- **Chat window** — the same assistant in a local browser window
  (standard-library HTTP server, 127.0.0.1 only).
- **Screen helper** — an always-on-top GTK bubble and a keyboard
  shortcut; one screenshot only when the user asks, answered by a local
  vision model, with the image never stored.
- **Remote GPU (optional)** — the model can run on a GPU machine over an
  SSH tunnel while all data stays on the laptop.

See [Development History](#development-history) below for how this was
built in phases, and `docs/architecture.md` for the full architecture
write-up and diagrams, `docs/evaluation.md` for the benchmark/metrics/
methodology, and `docs/security.md` for the security boundaries that
exist today.

## Demo

A few representative CLI interactions — see the linked sections for
full detail and the underlying implementation:

**Local RAG over your own documents** (see [RAG](#rag-phase-5b)):
```
you> /ingest .
Documents ingested: 4 (7 chunks, embedded in 0.157s)

you> What does project_notes.md say about the project lead?
# -> retrieved via FAISS + local embeddings, answer cited by filename
#    (never a fabricated source -- see "Source-aware" below)
```

**Tool use for real calculation, not a guess** (see [Tools](#tools-phase-3)):
```
you> What's 823 * 47?
# -> routed to python_analysis, a safe AST-based evaluator (no eval(), no shell)
```

**Explicit, user-controlled long-term memory** (see [Memory](#memory-phase-4)):
```
you> /memory add I prefer concise answers.
you> /memory list
# -> nothing is ever remembered automatically; only /memory add or
#    saying "Remember that ..." writes to long-term memory
```

**Tasks and reminders in plain English** (see [Tasks](#tasks-reminders-and-the-daily-briefing)):
```
you> remind me at 5 pm to email my supervisor
assistant> Reminder set: #4 Email my supervisor (reminder today at 5 pm).
you> what should I do now?
# -> ranked by code (overdue, due today, high priority, due soon), no model call
```

**Laptop actions** (see [Laptop control](#laptop-control)):
```
you> open my downloads folder
you> is the GPU busy?
you> run backup
assistant> Should I run the script "backup" (bash ~/bin/backup.sh)? Reply yes or no.
# -> scripts come only from the user's own list, and run only after a code-checked "yes"
```

**Deterministic identity/relationship resolution** (V1.2, verified live against the real model):
```
you> /memory add My name is Arjun.
you> /memory add Priya is my friend.
you> What is my friend's name?
assistant> Your friend is Priya.
# -> resolved from structured memory, zero LLM calls -- previously this
#    exact question could surface the user's OWN identity memory instead
#    ("My name is Arjun") via plain keyword overlap on "name"
you> Who is XYZ123?
assistant> I don't have information about XYZ123. ...
# -> genuinely unknown entities still fall through honestly, unaffected
```

## Stack

- Python 3.13 (any 3.10+ should work)
- [Ollama](https://ollama.com) serving a local instruct model:
  `qwen2.5:3b-instruct` by default (CPU), `qwen2.5:7b-instruct` on a GPU
- `qwen2.5vl:7b` (Ollama) as the optional vision model for the screen helper
- `sentence-transformers` + `faiss-cpu` + `pypdf` for local RAG (see below)
- `requests` for HTTP calls (Ollama, DuckDuckGo)
- `pytest` for unit tests
- Standard library only for tools/memory/logging/tasks and the chat
  window: `ast`, `csv`, `json`, `statistics`, `sqlite3`, `http.server`
- Screen bubble: GTK 3 through PyGObject (system Python), the
  `xdg-desktop-portal` screenshot API over D-Bus, GNOME custom shortcuts
  (`gsettings`)
- Desktop integration: `gtk-launch`, `xdg-open`, `wpctl`, `loginctl`,
  `notify-send`, SSH + `nvidia-smi`, and a systemd user timer for reminders

## Architecture

```
CLI / chat window / bubble -> ChatSession -> Diary, TaskStore, Laptop, notes agent
                                          -> ScreenAssistant -> OllamaProvider (vision model, no tools)
CLI -> Agent -> ModelRouter -> LLMProvider (interface) -> OllamaProvider -> Ollama
              -> ToolRegistry -> Tool (interface) -> PythonTool
                                                    -> FileTool
                                                    -> WebSearchTool -> WebSearchProvider (interface) -> FreeWebSearchProvider (DuckDuckGo)
                                                    -> LaptopTool -> Laptop
              -> MemoryStore (interface) -> SQLiteMemoryStore
              -> ExecutionLogger (interface) -> SQLiteExecutionLogger
              -> ContextManager (interface) -> LocalContextManager
              -> Retriever (interface) -> LocalRetriever -> EmbeddingProvider (interface) -> LocalEmbeddingProvider
                                                          -> VectorStore (interface) -> FAISSVectorStore
                                                          -> RAGDocumentStore (SQLite)
```

The Agent depends only on interfaces — `ModelRouter`, `ToolRegistry`/
`Tool`, `MemoryStore`, `ExecutionLogger`, `ContextManager`, `Retriever`
— never on a concrete backend. Swapping the LLM backend, search backend,
memory/log store, context-assembly strategy, or the embedding
model/vector store means writing a new class that implements the
relevant interface; no change to `Agent`, `ModelRouter`, or the CLI.
The terminal, the chat window and the bubble all go through the same
`ChatSession`, so they behave the same way. Full write-up and diagrams:
`docs/architecture.md`.

```
app/
├── main.py                       # ChatSession + CLI: commands, tools, memory, RAG ingestion, session resume
├── web.py                         # chat window server (127.0.0.1), also serves the bubble
├── web_static/index.html          # chat window page
├── config.py                      # env-based configuration (bad values fall back with a warning)
├── notes.py                       # read-only personal notes agent (no tools)
├── status.py                      # deterministic answers: model, time, privacy
├── tasks.py                       # TaskStore, date parser, "what next", daily briefing
├── reminders.py                   # reminder check for the systemd user timer
├── laptop.py                      # Laptop actions + LaptopTool, script confirmation
├── screen/
│   ├── image.py                   # PNG/JPEG checks without extra libraries
│   ├── capture.py                 # ScreenAccess gate + xdg-desktop-portal screenshot
│   └── ask.py                     # ScreenAssistant: screenshot + question -> vision model
├── bubble/
│   ├── ui.py                      # GTK 3 bubble and panel (thin)
│   ├── controller.py              # bubble logic, no GTK
│   ├── client.py                  # client for the chat window server (urllib)
│   └── shortcut.py                # GNOME keyboard shortcut
├── core/
│   ├── interfaces.py               # LLMProvider, Message, ModelResponse, ToolCall, ToolSpec
│   ├── state.py                    # AgentState, AgentStatus, ToolExecutionRecord
│   └── agent.py                    # Agent: execution loop + context + memory + RAG + logging + validation
├── context/
│   ├── base.py                     # ContextManager interface, AssembledContext
│   └── local.py                    # LocalContextManager: relevance selection, prompt structure
├── models/
│   ├── base.py                     # ModelProviderError
│   ├── router.py                   # ModelRouter, TaskCategory (rule-based, no ML)
│   └── providers/
│       └── ollama.py               # OllamaProvider(LLMProvider), incl. tool-call parsing
├── tools/
│   ├── base.py                     # Tool interface, ToolResult
│   ├── registry.py                 # ToolRegistry
│   ├── validation.py               # lightweight input_schema argument validation
│   └── builtin/
│       ├── python_tool.py           # PythonTool: safe AST-based expression evaluator
│       ├── file_tool.py             # FileTool: sandboxed txt/md/csv/json analysis
│       └── web_search.py            # WebSearchTool + WebSearchProvider + FreeWebSearchProvider
├── memory/
│   ├── base.py                     # MemoryStore interface, Session/StoredMessage/MemoryRecord
│   ├── sqlite_store.py             # SQLiteMemoryStore: sessions, messages, memories tables
│   ├── classifier.py               # memory type classification (identity, relationship, ...)
│   ├── identity.py                 # deterministic identity/relationship answers
│   └── diary.py                    # Diary: chat summaries, suggestions, search
├── logs/
│   ├── base.py                     # ExecutionLogger interface, AgentRunRecord/ToolExecutionLogRecord
│   └── sqlite_logger.py            # SQLiteExecutionLogger: agent_runs, tool_executions tables
├── rag/
│   ├── base.py                     # DocumentLoader/EmbeddingProvider/VectorStore/Retriever interfaces
│   ├── loaders.py                   # Text/Markdown/CSV/JSON/PDF loaders
│   ├── chunker.py                   # deterministic character-based chunking
│   ├── embeddings.py                # LocalEmbeddingProvider (sentence-transformers, CPU)
│   ├── vector_store.py              # FAISSVectorStore (persistent)
│   ├── document_store.py            # RAGDocumentStore (SQLite: chunk text + provenance)
│   ├── retriever.py                 # LocalRetriever (threshold-filtered)
│   └── ingest.py                    # DocumentIngestionService (/ingest, dedup via content hash)
└── evaluation/
    ├── benchmark.json               # 29 version-controlled tasks across 12 categories
    ├── schema.py                    # BenchmarkTask, TaskResult, load_benchmark()
    ├── scoring.py                   # deterministic scoring + failure taxonomy classifier
    └── report.py                    # aggregate metrics + human-readable report

scripts/
├── context_experiment.py         # Phase 5A before/after measurement (real Ollama, real results)
├── make_demo_pdf.py               # generates a small locally-built demo PDF (no download)
└── run_evaluation.py              # Phase 6 benchmark runner (real Agent, real Ollama)
```

## Setup

1. **Install Ollama** and make sure it's running.

   If you have root/sudo, the standard installer is easiest:
   ```
   curl -fsSL https://ollama.com/install.sh | sh
   ```

   Without sudo, you can install into your home directory instead:
   ```
   curl -L https://ollama.com/download/ollama-linux-amd64.tar.zst -o /tmp/ollama.tar.zst
   mkdir -p ~/.local/ollama
   zstd -d -c /tmp/ollama.tar.zst | tar -xf - -C ~/.local/ollama
   export PATH="$HOME/.local/ollama/bin:$PATH"
   export OLLAMA_MODELS="$HOME/.local/ollama/models"
   ollama serve &
   ```

2. **Pull a local model.** This project defaults to `qwen2.5:3b-instruct`
   (~1.9GB, CPU-friendly, good instruction following and native
   tool-call formatting for later phases):
   ```
   ollama pull qwen2.5:3b-instruct
   ```
   If your machine has less RAM or you want faster responses, any small
   Ollama instruct model will work — just set `OLLAMA_MODEL` accordingly.
   With a GPU, `qwen2.5:7b-instruct` gives noticeably better answers.
   For the optional screen helper, also pull a vision model:
   ```
   ollama pull qwen2.5vl:7b
   ```

3. **Install Python dependencies.** RAG pulls in `sentence-transformers`,
   which depends on `torch`. **Install the CPU-only torch wheel first**,
   or a plain `pip install` will pull PyTorch's default CUDA build —
   over 1.5GB of NVIDIA libraries this project never uses (verified: this
   happened during development on this machine, which has no GPU, and
   was corrected by installing CPU-only torch explicitly):
   ```
   python3 -m venv .venv
   .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
   .venv/bin/pip install -e ".[dev]"
   ```
   If you do have an NVIDIA GPU and want it used, skip the first `pip
   install` line and let the default `torch` install instead.

4. **Configure:**
   ```
   cp .env.example .env
   # edit .env if your Ollama host/model differ from the defaults
   ```
   Optional settings: `NOTES_DIR` (personal notes folder), `GPU_HOST`
   (SSH name of a GPU machine for GPU status), `VISION_MODEL` (turns the
   screen helper on).

5. **For the screen bubble only** (GNOME on Linux): the system Python
   needs GTK 3 (preinstalled on Ubuntu):
   ```
   sudo apt install python3-gi gir1.2-gtk-3.0
   ```

## Run

```
.venv/bin/python -m app.main
```

**Index your documents first** if you want RAG to have anything to
retrieve from:
```
.venv/bin/python -m app.main --ingest .          # index everything in data/documents/
# or, from inside the chat REPL:
you> /ingest .
```

### Chat window

```
.venv/bin/python -m app.web      # then open http://127.0.0.1:8765
```

Same assistant, same commands, in a browser window instead of the
terminal (`app/web.py`, standard library only). It listens on 127.0.0.1
only, refuses requests that come from other websites, and stops a few
minutes after the window is closed. Only one copy of the assistant runs
at a time (terminal or window), because two writers could corrupt the
FAISS index.

### Screen bubble and reminders

```
/usr/bin/python3 -m app.bubble                    # the bubble (talks to the chat window server above)
/usr/bin/python3 -m app.bubble.shortcut '<Super>j'   # set the GNOME keyboard shortcut
.venv/bin/python -m app.reminders --install       # reminders even when the chat is closed
```

## Test

```
.venv/bin/pytest
```

Unit tests mock all HTTP calls and use a fake embedding provider — they
do not require Ollama or network. Anything that would act on the real
computer (opening apps, volume, screen lock, scripts, screenshots, the
screenshot portal, GNOME settings) is replaced by fakes, and the real
entry points fail if a test reaches them. The bubble's GTK windows were
checked on a headless broadway display with a fake server. One test loads the real embedding
model to prove `LocalEmbeddingProvider` genuinely works (~10-15s,
accepted as the one deliberately real test in the suite).

## Hardware notes

Model selection should match your actual hardware, not the biggest model
available. This project was developed and tested on an 8-core CPU with
~21GB available RAM and **no dedicated GPU** (CPU-only inference). A 3B
instruct model was chosen specifically to keep latency reasonable under
those constraints — a larger model would run but respond noticeably
slower. If you have a GPU, larger local models (7B+) will perform better
and can be swapped in via `OLLAMA_MODEL` with no code changes.

**Running the model on a GPU machine.** Everything except the model can
stay on the laptop: run `ollama serve` on the GPU machine bound to
`127.0.0.1`, open an SSH tunnel (`ssh -N -L 11500:127.0.0.1:11500 gpu-box`)
and set `OLLAMA_HOST=http://127.0.0.1:11500` plus `OLLAMA_LOCATION` (so
`/status` reports where inference really happens). Notes, documents, the
index and chat history never leave the laptop; only the prompt does,
encrypted. With `qwen2.5:7b-instruct`, generation went from ~6.8 tokens/s
on the 8-core CPU to ~100 tokens/s on an RTX 2080 Ti (11 GB).

## Tools (Phase 3)

- **`python_analysis`** — safe arithmetic/statistics via a restricted
  AST-based evaluator. No `eval()`, no shell, no imports; not a sandbox.
  See `docs/security.md` §1.
- **`file_tool`** — reads/analyzes `.txt`/`.md`/`.csv`/`.json` files,
  sandboxed to `data/documents/` (absolute paths and `..` traversal are
  rejected). No PDF support here specifically — RAG's `PDFLoader` (below)
  handles PDFs for retrieval, a different capability. See `docs/security.md` §2.
- **`laptop`** — one tool with an `action` field for computer requests
  (open, search a site, find files, system/GPU status, volume, lock,
  scripts). Offered only when the request is about the computer; see
  [Laptop control](#laptop-control).
- **`web_search`** — **experimental**, backed by DuckDuckGo's free,
  key-less Instant Answer API. Verified live: reliable for well-known
  encyclopedic topics, returns zero results for most current-events
  queries. Reports "no results" honestly rather than fabricating an
  answer. See the module docstring in `app/tools/builtin/web_search.py`
  for the full evaluation of zero-cost search options.

`data/documents/` ships with example files used to verify `file_tool`
and RAG end to end: `test_data.csv`, `project_notes.md`, `rag_demo.md`
(a research-notes-style document with several checkable facts), and
`rag_demo_paper.pdf` (a small, locally-generated synthetic "paper" — not
downloaded, see `scripts/make_demo_pdf.py` — used to prove genuine
multi-page PDF ingestion and page-number attribution).

## Memory (Phase 4)

- **Conversation memory**: every session persists to SQLite
  (`data/assistant.db`). The CLI resumes your most recent session on
  startup — restart it and your conversation continues. `/new` starts a
  fresh one.
- **Long-term memory is explicit, never automatic.** The model never
  decides what to remember. Two controlled ways to save something:
  `/memory add <text>`, or just say `"Remember that <fact>"` in normal
  chat (handled deterministically, no LLM call involved). `/memory list`
  and `/memory delete <id>` give full control over what's stored.
- **Retrieval is deterministic keyword matching, not semantic search** —
  no embeddings in this phase. `SQLiteMemoryStore` ranks candidates;
  `ContextManager` (below) caps and formats what's actually injected.
- **V1.2: structured classification + deterministic identity/relationship
  resolution.** A fact saved via `/memory add` or `"Remember that ..."`
  is classified (regex-based, no LLM, no embeddings) into a semantic
  type — `USER_IDENTITY`, `RELATIONSHIP`, `USER_ATTRIBUTE`,
  `GENERAL_PERSONAL_FACT`, or `UNKNOWN` — and stored as structured
  metadata alongside the existing free-text content (backward-compatible
  SQLite migration; pre-V1.2 databases and memories keep working
  unchanged). Questions like `"who am I"`, `"what is my name"`, and
  `"who is my friend"` are then answered directly from that structure
  instead of asking the model to infer, from unstructured prose, whether
  a name refers to the user or someone else — fixing a real, reproduced
  failure where a stored `"My name is X"` could be misread as answering
  `"what is my friend's name?"`. A relationship is only ever recorded
  from an explicit statement (`"X is my friend"`) — never inferred from
  an unrelated mention (`"X called me yesterday"`) — and a genuinely
  unknown person still gets an honest "I don't have that" answer,
  unaffected. See `docs/architecture.md`'s `MemoryStore` section for the
  full design.
- See `docs/security.md` §9 for the full memory-safety writeup (what's
  controlled, what isn't yet — e.g. no automatic filtering of
  secret-shaped text).

## Personal notes (read-only)

Set `NOTES_DIR` in `.env` to a folder of `.md`/`.txt` notes, then ask
things like "What should I focus on this week?", or use `/notes`,
`/notes <question>` and `/review` (reviews the last 7 files in
`daily_logs/`, named by date). Notes are read live from disk and never
written. These questions run with no tools, so they cannot trigger a web
search. Answers are saved in the local conversation history like any
other chat. Code: `app/notes.py`.

## Diary: memory that grows

When a chat ends (`/exit`, `/new`, or closing the window), the new
messages are summarised by the model into a short dated entry: what was
worked on, results, decisions, open items. The three most recent entries
go into every prompt as background, so you can say "continue where we
left off" without retelling the story. A question about the past ("what
did we decide last week about…") also searches older entries and
messages. Code: `app/memory/diary.py`.

If a chat ended while the model couldn't be reached, its entry is written
at the next start on a background thread, so the chat opens right away;
`/exit` and `/new` wait for that run, so nothing is summarised twice.

The same pass suggests facts worth keeping ("My thesis deadline is 15
March."). They only become long-term memories after `/keep`; `/dismiss`
drops them. Other commands: `/diary`, `/diary now`, `/diary delete <id>`,
`/recall <words>`, `/suggestions`.

Things learned while testing on real chats with the 7B model:

- One entry per day. Mixing days produced entries with misleading dates.
- The summariser repeated wrong assistant answers as facts, so assistant
  lines are labelled "unverified" in the transcript, and the diary is
  framed to the model as "may have been wrong, check before relying on it".
- A short chat waits for more messages, but never blocks later days.
- On first use only the most recent 120 messages are summarised.

## Tasks, reminders and the daily briefing

A local to-do list in the same database, used in plain English or with
commands. Code: `app/tasks.py`, `app/reminders.py`.

| Say | Or type |
|---|---|
| "add task finish chapter 3 by Friday, high priority" | `/task finish chapter 3 by Friday !` |
| "remind me at 5 pm to email my supervisor" | `/remind 5pm email my supervisor` |
| "show my tasks" | `/tasks` |
| "done with chapter 3" | `/done 3` (also `/drop 3`, `/reopen 3`) |
| "what should I do now?" | `/next` |
| "good morning" | `/today` |

None of this goes through the model, so it is instant and can't be made
up. Dates like "tomorrow", "next Monday", "25 Dec", "25/12", "end of the
month", "in 20 minutes" and "at 5" are worked out by a small parser. The
model gets the open tasks as background, so it can talk about them, but
it is told it can't add or finish tasks itself.

- **Briefing.** The first start of each day shows overdue tasks, what's
  due today, reminders still to come, the week ahead, what to start
  with and why, and the last diary entry.
- **What next.** Ranked by: overdue, due today, high priority, due soon.
- **Tasks noticed in chats.** When the diary is written, things you said
  you still need to do are suggested as tasks ("Send the draft chapter to
  the supervisor, by Tue 22 Dec"); `/keep` adds them. A deadline like "by
  Friday" counts from when you said it, not from when the diary was
  written.
- **Reminders** pop up as desktop notifications while the chat or window
  is open. To get them when it's closed too, run
  `python -m app.reminders --install`: a systemd user timer runs a
  small check every minute. It doesn't load the model. Each reminder is
  claimed in the database before it's shown, so it never appears twice.

## Laptop control

The assistant can act on the computer (`app/laptop.py`): open apps,
folders, files and websites, search a site, find files, show system
status and the GPU machine's load (over SSH, read-only), set the volume,
lock the screen, and run the user's own scripts.

Common phrasings ("open chrome", "open my downloads folder", "search
youtube for lofi music", "volume 30", "is the GPU busy?") are matched by
code and answered instantly. Everything else goes to the model through a
`laptop` tool, which is only offered when the request is about the
computer.

Safety is enforced in code, not left to the model:

- only installed desktop apps; only http/https sites
- files and folders only inside the home folder, never hidden ones
  (`.ssh`, `.config`) and never programs or scripts, so opening can't run
  anything
- scripts only from `data/laptop_scripts.json` (written by the user), and
  only after the user replies "yes" to the assistant's own question. The
  reply is checked by code; the model can ask but not confirm. A question
  expires after 5 minutes, and any other reply cancels it.
- nothing deletes, moves or edits files

```json
{"backup": {"command": "bash ~/bin/backup.sh", "about": "back up my thesis"},
 "screening": {"command": "python screen.py", "folder": "~/thesis/code", "background": true}}
```

Two problems found by testing with the 7B model, and fixed:

- **Dropped tool calls.** Ollama sometimes returned an empty answer
  although the model had written a valid tool call (its parser lost it).
  The provider now retries once with the tool list in the prompt and
  reads the `<tool_call>` block itself, accepting only tools that were
  offered.
- **Claimed actions.** Asked to turn the sound down, the model answered
  "I've adjusted the volume" without calling the tool. Claims like that,
  with no tool run, now trigger one correction that asks the model to call
  the tool or take the claim back.

## Screen helper (the bubble)

A small round "J" button stays on top of every app (`app/bubble`). Click
it to chat with Jarvis without leaving what you're doing. Press the
shortcut (or "Look at my screen") and Jarvis takes one screenshot and
answers questions about it with a local vision model (`qwen2.5vl:7b`).

```
/usr/bin/python3 -m app.bubble                       # start the bubble
/usr/bin/python3 -m app.bubble.shortcut '<Super>j'   # the keyboard shortcut (GNOME)
/usr/bin/python3 -m app.bubble.shortcut off          # remove it
```

How it fits together:

- The bubble is a separate GTK 3 process (system python, XWayland, since
  GNOME Wayland doesn't let native windows stay on top). It talks to the
  same local chat server as the window (`/api/screen/*` in `app/web.py`),
  so if it breaks, terminal and window Jarvis are unaffected.
- Screenshots come from the desktop's screenshot portal
  (`xdg-desktop-portal`), and only through one gate (`ScreenAccess`) that
  accepts captures the user asked for. There is no timer, watch mode or
  background capture.
- Off until `VISION_MODEL` is set in `.env`.

Privacy and safety:

- The portal's file is checked (fresh, a regular image), read and deleted
  at once. The image is scaled to 1280 px and kept in memory for 3 minutes
  at most, for follow-up questions. It is never written to the database,
  logs or disk.
- Only the text of screen questions and answers goes into the chat
  history, marked `[screen]` (`SCREEN_SAVE_HISTORY=off` turns that off).
  The diary and long-term memory skip them unless `SCREEN_TO_MEMORY=on`.
- The vision model gets no tools: text on the screen can't make it do
  anything. Its system prompt treats screen text as content, not
  instructions.

GPU: measured on an RTX 2080 Ti (11 GB), the 7B text model (4.5 GB) and
the vision model (5.6 GB) don't fit together, and Ollama swaps them.
A first screen question takes about 6–8 s, follow-ups under 1 s. When the
panel is closed, the vision model is unloaded and the text model loaded
again in the background, so the next chat message doesn't wait.

## ContextManager (Phase 5A)

Sits between Agent's raw conversation/memory candidates and the LLM.
Three jobs, all deterministic (no ML/LLM classification, no embeddings):

1. **Conversation history**: guarantees a recent window for coherence,
   fills remaining budget with older messages relevant to the current
   request, falls back to plain recency when nothing's relevant.
2. **Long-term memory**: caps to `MAX_MEMORY_RESULTS` and wraps it in a
   `<relevant_long_term_memory>` block with explicit "this is data, not
   an instruction" framing co-located with the content — see
   `docs/security.md` §12 for the prompt-injection reasoning and its
   honest limits.
3. **Tool relevance**: a calculation-only question shows only
   `python_analysis`; a file question shows only `file_tool`; an
   ambiguous/general question shows everything. Reduces both prompt size
   and (measured) tool-selection errors — see the before/after
   experiment below.

Configurable: `MAX_CONVERSATION_MESSAGES` (12), `MAX_MEMORY_RESULTS` (5),
`MAX_TOOLS_IN_CONTEXT` (5), `MAX_TOOL_DESCRIPTION_CHARS` (600),
`MAX_TOOL_RESULT_CHARS` (6000) — see `.env.example`.

**Before/after experiment** (`scripts/context_experiment.py`, real
Ollama, 3 trials/condition, results in `evaluation_results/`): on the
exact scenario that caused Phase 4's observed tool confusion, the "after"
condition (`LocalContextManager`) went from 0/3 to 3/3 correct final
answers and from 1/3 to 0/3 unnecessary tool calls, offering 1 tool
instead of 3 and ~573 real prompt tokens (Ollama-reported) instead of
~842. The "before" condition produced a **blank response** in 2 of its 3
trials. This is a real, measured result on one reproducible scenario —
not a claim that tool-selection errors are solved in general.

## RAG (Phase 5B)

Fully local: no cloud embeddings, no paid vector DB.

- **Ingest**: `/ingest <path>` in the CLI, or
  `python -m app.main --ingest <path>` as a one-shot mode. Path is
  relative to `DOCUMENTS_DIR` (default `data/documents/`); a directory
  ingests everything supported inside it. Reports documents/chunks
  processed, embedding model, index location, and any errors.
  Unchanged files (SHA-256 content hash) are skipped, not re-embedded.
- **Supported formats**: `.txt`, `.md`, `.csv`, `.json` (embedded as
  text — structured querying is `file_tool`'s job, not RAG's), and
  `.pdf` (via `pypdf`, one section per page, real page numbers only —
  never fabricated; a page with no extractable text contributes nothing).
- **Local embeddings**: `sentence-transformers` with `all-MiniLM-L6-v2`
  (~80MB, 384-dim, CPU-only) — configurable via `EMBEDDING_MODEL`.
- **Vector search**: `FAISSVectorStore` (exact inner-product search,
  L2-normalized vectors = cosine similarity), persisted to
  `data/vector_store/faiss.index` and reloaded on restart — **verified**:
  a fresh process recovered the exact vector count and document list a
  prior process had indexed.
- **Retrieval is threshold-filtered, not top-k-regardless-of-relevance**:
  `RAG_SCORE_THRESHOLD` (default 0.3) — a query with nothing relevant
  indexed retrieves nothing, rather than forcing in unrelated chunks.
  This threshold is also what keeps RAG from being forced onto every
  request: the Agent always calls the retriever, but an irrelevant query
  (arithmetic, small talk) simply clears nothing above threshold. A
  similarity score is a relevance signal, not a correctness guarantee —
  never claimed otherwise.
- **Source-aware, integrated through `ContextManager`, never bypassing
  it**: retrieved passages appear in their own `<retrieved_documents>`
  block, framed as untrusted reference material to cite, not obey (same
  pattern as long-term memory — see `docs/security.md` §13), each with a
  `Source: filename[, page N]` line the model is instructed to cite and
  never fabricate a page number for.
- **Real end-to-end results** (see `docs/architecture.md` for full
  detail): ingestion of 4 real documents took 0.157s total and produced
  7 chunks; retrieval latency averaged 6.8ms; the retriever correctly
  found the right chunk (verified by inspecting the actual retrieved
  text, not by trusting the model's answer) in every one of 3 direct
  test queries — but the model's final answer was only correct in 1 of
  those 3, the same small-model context-utilization limitation already
  documented for memory, now also observed for RAG. Non-RAG questions
  (arithmetic, current events) were unaffected and still routed to
  `python_analysis`/`web_search` correctly.

Configurable: `EMBEDDING_MODEL`, `RAG_INDEX_PATH`, `RAG_CHUNK_SIZE` (800),
`RAG_CHUNK_OVERLAP` (100), `RAG_TOP_K` (4), `RAG_SCORE_THRESHOLD` (0.3),
`RAG_MAX_DOCUMENT_SIZE_BYTES` (10MB), `DOCUMENTS_DIR` — see `.env.example`.

## Execution logging (Phase 4)

Every agent run and every tool call is persisted to SQLite
(`agent_runs`, `tool_executions` tables) — model used, task category,
status, iteration count, duration, and per-tool success/duration/error.
Tool *output text* is deliberately not stored, only its size — see
`docs/security.md` §10.

## Evaluation (Phase 6)

`scripts/run_evaluation.py` runs `app/evaluation/benchmark.json` (29
tasks, 12 categories) against the real production `Agent` — same code
path as the CLI, isolated SQLite/FAISS storage per run so results are
reproducible. Full methodology, metric definitions, and the failure
taxonomy: `docs/evaluation.md`.

**Baseline run** (`qwen2.5:3b-instruct` via Ollama, one complete run —
see `docs/evaluation.md`'s Known limitations on why one run, and treat
individual task results as one sample, not a stable rate):

| Metric | Result |
|---|---|
| Overall success (deterministic + open-ended-but-checkable tasks) | 75.0% (n=20) |
| Tool selection accuracy | 86.2% (n=29) |
| Unnecessary tool-call rate | 10.3% (n=29) |
| Tool execution success rate | 89.5% (n=19) — the only 2 failures were the *deliberate* failure-handling test cases |
| Memory retrieval correctness (system-level) | **100%** (n=6) |
| RAG retrieval recall@1 / recall@k (system-level) | **100%** / **100%** (n=3 / n=4) |
| RAG source correctness (did the answer cite the filename?) | **0%** (n=3) |
| Deterministic answer correctness | 79.0% (n=19) |
| Error rate (crashes/timeouts) | 0.0% (n=29) |
| Avg iterations / end-to-end latency | 1.66 / 13.4s |
| Avg tool execution latency / RAG retrieval latency | 0.085s / 0.41s |

**The headline finding, confirmed formally**: the memory and RAG
*systems* were correct 100% of the time they were checked — every
expected memory and every expected document chunk was actually present
in the assembled prompt. The model still gave a wrong or incomplete
final answer in several of those same cases (e.g. calling an
unnecessary `web_search` instead of reading a `<retrieved_documents>`
block that already had the answer, or citing no source at all even when
instructed to). This is the same pattern Phase 4/5A/5B found informally,
now measured with a real number and a system-level check that isn't
just "did the final answer look right."

Two other concrete failures worth naming: `d2` asked for a CSV column
mean and the model skipped `file_tool` entirely, computing a wrong
number via `python_analysis` instead of reading the real data. `a2`
("what is the opposite of hot") answered based on a claimed web search
that **never happened** (`actual_tools: []`) — a fabricated tool-use
narrative, not a tool-use bug. Both are recorded and classified, not
patched — Phase 6 is measurement only, no agent behavior was changed
based on these results.

Raw results: `evaluation_results/run_20260822T141602Z.json`. Summary
(preserved as-is, not overwritten by later runs):
`evaluation_results/v1.0_baseline_summary.json`.

**V1.1 (reliability pass, same unchanged benchmark)**: four targeted,
deterministic fixes aimed directly at the failures above -- see
`docs/evaluation.md`'s "V1.1: reliability pass results" for the full
comparison and what changed. Headline deltas: overall success 75.0% →
**90.0%**, tool selection 86.2% → **93.1%**, RAG source correctness 0% →
**100%**, unnecessary tool-call rate 10.3% → **6.9%**. All four named
failures above (`a2`, `d2`, `g2`, `h2`) are `correct` in V1.1; one task
(`k1`) regressed, discussed there along with why it isn't attributed to
any specific V1.1 change. Raw results:
`evaluation_results/run_20260822T215949Z.json`.

**V1.2 (deterministic identity/relationship memory resolution)**: this
benchmark contains no task shaped like V1.2's actual target failure
("who am I", "who is my friend" -- see Memory section above), so its
result is essentially flat versus V1.1, as expected rather than a
failure to improve: overall success 90.0%, tool selection 93.1%, RAG
source correctness 100%, deterministic answer correctness 94.7% →
**100%**. Two individual tasks moved in opposite directions
(`k1_context_heavy_memory_stress` improved, `g1_long_term_memory_basic`
regressed); neither task's prompt matches any V1.2 code path, and
direct re-reproduction of `g1`'s scenario (4/4 trials against the real
model) contradicted a deterministic cause -- consistent with this
benchmark's already-documented model-level run-to-run variance, not a
V1.2 regression. V1.2's actual fix is verified by 37 new targeted
regression tests and a live CLI run reproducing and confirming the
exact reported bug is gone. Raw results:
`evaluation_results/run_20260823T065043Z.json`. Summary (current):
`evaluation_results/latest_summary.json`.

## What's not here yet

Optimizing the agent based on Phase 6's findings is deliberately not
done this phase (see `docs/evaluation.md`). Long-term memory retrieval
(as opposed to RAG document retrieval, which is now embedding-based)
still has no embeddings/vector search, no automatic memory extraction,
and can false-positive on common words (see `docs/architecture.md`).
Conversation history outside the context window is no longer simply
lost: the diary summarises each chat, but diary search is keyword-based,
not semantic. RAG has no total-index-size bound and no vector deletion on
document update (old vectors stay in FAISS but are excluded from
retrieval via a metadata filter — see `docs/security.md` §13). See
`docs/architecture.md`'s Known limitations for the full honest detail,
including real examples — for both memory and RAG — of this project's
small local model not always using context it was correctly given, even
with `ContextManager` in place.

Planned next: a planner + checker for hard questions, streaming replies,
voice (wake word, faster-whisper, Piper), phone integration through KDE
Connect, Gmail and calendar summaries, and better web search (Brave
Search API with DuckDuckGo as a backup).

## Development History

This was built incrementally, phase by phase, each one adding a
verified capability on top of the last:

- **Phase 1** — basic chat loop.
- **Phase 2** — agent core.
- **Phase 3** — three real tools.
- **Phase 4** — persistent conversation memory, controlled long-term
  memory, and persistent execution logging.
- **Phase 5A** — `ContextManager`.
- **Phase 5B** — a fully local RAG pipeline.
- **Phase 6** — a reproducible evaluation framework: a 29-task
  benchmark run against the real production `Agent`, measuring system
  behavior (tool selection, memory/RAG retrieval correctness)
  *separately* from model answer correctness, with an explicit failure
  taxonomy.
- **V1.1** — a reliability pass on top of Phase 6's unchanged benchmark:
  tool-use provenance (preventing hallucinated tool-use claims), dynamic
  tool availability across Agent iterations, RAG-authoritative zero-tool
  answers, and memory stopword filtering.
- **V1.2** — deterministic identity/relationship memory resolution:
  explicit personal facts are classified into a semantic type and
  high-confidence identity/relationship questions are answered directly
  from that structure instead of asking the model to infer them from
  prose, fixing a reproduced identity-confusion failure.
- **Personal notes** — a read-only notes agent with no tools, plus fixes
  for running the 7B model.
- **Chat window and remote GPU** — a local browser chat window,
  single-instance locking, and running the model on a GPU machine over an
  SSH tunnel (~6.8 → ~100 tokens/s).
- **Diary** — memory that grows: chat summaries as background, with
  suggested facts and tasks saved only on `/keep`.
- **Tasks and reminders** — deterministic tasks, dates, ranking, daily
  briefing and desktop reminders.
- **Laptop control** — laptop actions with code-enforced safety rules, plus
  fixes for dropped tool calls and claimed-but-not-done actions.
- **Screen helper** — the always-on-top bubble and shortcut, capture only
  on request, a local vision model, and images never stored.
