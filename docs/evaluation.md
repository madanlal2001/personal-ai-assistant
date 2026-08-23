# Evaluation Framework

Phase 6. This document explains the benchmark, the metrics, the failure
taxonomy, and the honest limitations of automated evaluation for an
agentic system with an open-ended LLM in the loop.

## Philosophy

This framework exists to **measure**, not to optimize. No metric here is
invented; every number in a results file came from an actual
`Agent.run()` call against the real, running production code path
(`app/main.py`'s wiring — the same `Agent`, `ModelRouter`,
`ContextManager`, tools, memory store, and RAG pipeline the CLI uses).
There is no separate "fake" evaluation agent.

The central design goal, repeated throughout this codebase's docs
because it keeps mattering: **separate system performance from model
performance**. Phase 4 and Phase 5B both found cases where the system
correctly retrieved the right memory or document chunk, but the 3B model
still gave a wrong final answer. A naive `success = final_answer_correct`
metric cannot tell those two failure modes apart — and conflating them
is exactly the trap this framework is built to avoid. See "The
memory/RAG vs. model distinction" below.

## Benchmark design

`app/evaluation/benchmark.json` — 29 version-controlled tasks (`version`
field in the file) across 12 categories, loosely matching the phases
that built each capability:

| Category | Tests |
|---|---|
| `direct_reasoning` | Simple logic/fact, no tool needed |
| `arithmetic` | `python_analysis` correctness |
| `python_tool` | `python_analysis` on slightly less trivial expressions |
| `file_analysis` | `file_tool` on the real `test_data.csv`/`project_notes.md` |
| `web_search` | `web_search` tool selection (result content is inherently non-deterministic, see below) |
| `conversation_memory` | Recall from same-session prior turns |
| `long_term_memory` | Explicit `/memory add`-equivalent recall, distractor memories, deletion |
| `rag_retrieval` | Retrieval from the real `rag_demo.md`/`rag_demo_paper.pdf`, including a negative case |
| `multi_step` | Sequences like `file_tool` → `python_analysis` |
| `tool_failure_handling` | Missing file, malformed JSON, empty search results |
| `context_heavy` | Reproduces the Phase 4/5A/5B stress scenario (accumulated history + memory/RAG + tools together) |
| `negative_no_tool` | Greetings/opinions — no tool should fire |

Each task (`BenchmarkTask` in `app/evaluation/schema.py`) can define:
`expected_tools` (the tools that must be called), `acceptable_extra_tools`
(tools that may *also* be called without being flagged as unnecessary —
used where more than one valid implementation exists, e.g. a CSV mean
question can be answered by `file_tool` alone or by `file_tool` +
`python_analysis`), `expected_answer_contains` (ANY-of substring match
against the final answer, case-insensitive — never exact string
matching), `expected_context_contains`/`expected_context_not_contains`
(ALL-of presence/absence check against the *actual assembled prompt*,
not the answer — this is the system-level check), `expected_source` +
`requires_rag` (for RAG recall), `expect_no_retrieval` (negative RAG
case), `expect_tool_failure` (a tool failing gracefully is the *correct*
outcome), `open_ended` (skip automatic answer scoring), and `setup`
(prior turns or memory writes needed before the real prompt runs).

Facts referenced by file/RAG tasks (row counts, means, specific document
sentences) were verified against the actual current content of
`data/documents/` — see the benchmark file's own `description` field and
Phase 3/5B's verified measurements.

## Deterministic vs. open-ended tasks

**Deterministic** tasks (arithmetic results, CSV statistics, a specific
document fact, a specific memory fact) get `expected_answer_contains`
and are auto-scored. **Open-ended** tasks (`open_ended: true` — document
summaries, opinions, web search result quality) are never auto-scored
for correctness: `success` is recorded as `null`/`not_evaluated`, and
`final_answer` plus all system-level diagnostics are still fully
recorded for manual review. Pretending an automated substring match can
judge prose quality would be a fabricated metric — this framework
refuses to do that.

## The memory/RAG vs. model distinction

This is the framework's most important design decision, so it's worth
being explicit about *how* it's implemented, not just that it exists.

`Agent` gained four diagnostic fields on `AgentState` in Phase 6
(`app/core/state.py`): `selected_tool_names` (what `ContextManager`
offered), `included_memory_ids`, `included_chunk_ids`, and
`included_history_count` — all values `ContextManager` already computed
internally (`AssembledContext`, since Phase 5A/5B) but that were
previously discarded once the message list was built. Recording them is
purely additive — it changes nothing about what the agent decides to do,
only what a caller can observe after the fact.

Scoring uses these, not the final answer text, to determine whether the
*system* did its job:
- **Memory**: `expected_context_contains` is checked against the actual
  assembled prompt (`state.messages`) — did the relevant memory/history
  text really get sent to the model? This is `memory_hit` in
  `retrieval_details`, independent of what the model said next.
- **RAG**: `expected_source` is checked against
  `retrieved_document_sources` (resolved from `state.included_chunk_ids`
  via `RAGDocumentStore`, done by the runner) — did the retriever
  actually find and include the right document? This is `retrieval_hit`
  / `retrieval_recall_at_1`, independent of the final answer.

Only *after* the system-level check passes does the classifier look at
`expected_answer_contains`. If the system was right but the answer was
still wrong, the failure category is `context_failure` — a distinct,
first-class category, not lumped in with `model_answer_failure` (general
wrong answers unrelated to memory/RAG) or `memory_failure`/
`retrieval_failure` (the system itself didn't find the right thing).
This three-way split is what "the evaluation framework must expose that
difference" (Phase 6 instructions) actually means in code.

## Failure taxonomy

One **primary** category per task (`app/evaluation/scoring.py::_classify`,
priority order below) — a task can exhibit more than one issue
internally (visible in `retrieval_details`/`tool_execution_details`),
but exactly one category is reported as *the* classification, because
"success=false" alone isn't actionable for engineering analysis.

1. `system_error` / `timeout` — the run itself errored or hit
   `MAX_ITERATIONS`. Nothing downstream is meaningful to classify further.
2. `tool_failure` — for `expect_tool_failure` tasks: the tool didn't
   actually fail, or the agent produced a blank response instead of
   handling it gracefully. For ordinary tasks: an *expected* tool was
   called but failed for a reason the task didn't anticipate.
3. `wrong_tool` — an expected tool was never called.
4. `unnecessary_tool` — a tool was called that wasn't expected (and
   isn't in `acceptable_extra_tools`).
5. `memory_failure` / `retrieval_failure` — system-level: the expected
   memory/document content was not actually present in the assembled
   prompt.
6. `not_evaluated` — open-ended, or no answer criteria defined. Not a
   failure; explicitly separate from `success=False`.
7. `context_failure` — system-level retrieval was correct, but the
   final answer was still wrong. The signature Phase 4/5B failure mode.
8. `model_answer_failure` — wrong answer with no memory/RAG involved
   (general reasoning/arithmetic/tool-output-reading error).
9. `correct` — tool selection matched, system-level checks (if any)
   passed, and the answer matched.

## Metrics

Computed in `app/evaluation/report.py::compute_summary`. Every metric is
`{"value": ..., "n": ...}` — `n` is the number of tasks that metric was
actually computed over, and `value` is `null` when `n=0`, never a
fabricated number. Metrics never mix populations silently (e.g. RAG
source correctness is computed only over tasks that had a retrieval
*hit* — citing a source you never retrieved isn't a coherent question).

- **Overall success rate**: over tasks with `success != null` (excludes
  open-ended).
- **Tool selection accuracy**: over tasks that reached tool-selection
  classification (excludes hard system errors) — fraction not classified
  `wrong_tool`/`unnecessary_tool`.
- **Unnecessary tool-call rate**: fraction of *all* tasks classified
  `unnecessary_tool`.
- **Tool execution success rate**: over every individual tool
  invocation across all tasks (not per-task) — a tool-level, not
  task-level, denominator.
- **RAG recall@k / recall@1**: over tasks with `requires_rag` and a
  known `expected_source`.
- **RAG source correctness**: over tasks where retrieval was a *hit* —
  did the final answer actually cite the retrieved source's filename?
- **Memory retrieval correctness**: over tasks with
  `expected_context_contains`/`expected_context_not_contains` defined.
- **Deterministic answer correctness**: over tasks with
  `expected_answer_contains` and not `open_ended`.
- **Avg iterations / end-to-end latency / tool execution latency / RAG
  retrieval latency**: tool execution latency comes from
  `ToolResult.metadata["execution_seconds"]` (populated by
  `python_analysis`/`file_tool`/`web_search` since Phase 3); RAG
  retrieval latency is the combined embed+search+join time measured
  around `Retriever.retrieve()` in `Agent` (Phase 6) — **not** broken
  down into embedding-only vs. search-only; that would need deeper
  instrumentation of `LocalRetriever` not added this phase, to avoid
  scope creep for a granularity the benchmark doesn't otherwise need.
- **Error rate**: fraction of tasks classified `system_error`/`timeout`.

## Baseline run results (real, `qwen2.5:3b-instruct`, one complete run)

Run `20260822T141602Z`, `evaluation_results/run_20260822T141602Z.json`.
Zero fabricated numbers — every value below is copied directly from that
file. No agent behavior was changed based on these results (Phase 6 is
measurement only).

| Metric | Value |
|---|---|
| Overall success | 75.0% (n=20) |
| Tool selection accuracy | 86.2% (n=29) |
| Unnecessary tool-call rate | 10.3% (n=29) |
| Tool execution success rate | 89.5% (n=19) |
| Memory retrieval correctness | 100% (n=6) |
| RAG recall@1 / recall@k | 100% (n=3) / 100% (n=4) |
| RAG source correctness | 0% (n=3) |
| Deterministic answer correctness | 79.0% (n=19) |
| Error rate | 0.0% (n=29) |
| Avg iterations | 1.6552 |
| Avg end-to-end latency | 13.4284s |
| Avg tool execution latency | 0.0853s (n=17) |
| Avg RAG retrieval latency | 0.4127s (n=29) |
| Not automatically evaluated (open-ended) | 9 of 29 |

**Category breakdown** (success rate over the tasks in that category
with automatic scoring, `n_scored`):

| Category | n | Success | Failures |
|---|---|---|---|
| arithmetic | 3 | 100% (3) | — |
| context_heavy | 2 | 100% (2) | — |
| conversation_memory | 2 | 100% (2) | — |
| direct_reasoning | 2 | 50% (2) | 1 `model_answer_failure` |
| file_analysis | 3 | 50% (2) | 1 `wrong_tool`, 1 open-ended |
| long_term_memory | 3 | 33.3% (3) | 2 `unnecessary_tool` |
| multi_step | 2 | 100% (2) | — |
| negative_no_tool | 2 | — | 2 open-ended (tool selection correct: 0 tools called, both times) |
| python_tool | 2 | 100% (2) | — |
| rag_retrieval | 3 | 50% (2) | 1 `unnecessary_tool`, 1 open-ended (negative case, correctly retrieved nothing) |
| tool_failure_handling | 3 | — | 3 open-ended, all 3 handled gracefully |
| web_search | 2 | — | 2 open-ended |

### Failure analysis

Only causal claims the data actually supports; anything else is labeled
a hypothesis.

1. **`h2_rag_pdf_page_fact`** — "What is the demo constant on page 2?"
   `retrieval_hit: true`, `retrieval_recall_at_1: true` (the retriever
   found the exact right chunk, from `rag_demo_paper.pdf`, page 2,
   first). The model called `web_search` anyway, got nothing, and gave
   an incorrect answer. **System: correct. Model: did not use the
   context it was given.** This is not a hypothesis — the retrieval
   check and the tool call are both directly observed in the same
   result record.

2. **`g2_long_term_memory_with_distractors`** — "What is my primary
   research project?" `memory_hit: true` (the correct memory,
   "computational refrigerant screening," was present in the assembled
   prompt, despite 2 distractor memories also being stored). The model
   called `web_search` anyway and reported it couldn't find the answer.
   **Same pattern as #1, different subsystem (long-term memory instead
   of RAG).** Directly observed, not inferred.

3. **`d2_file_analysis_column_mean`** — "What is the average value of
   column Tc?" Expected `file_tool` (which would return the real,
   correct mean, 17.06); the model instead called only
   `python_analysis` and reported **16** — a fabricated number, not
   derived from the actual CSV data at all (no `file_tool` call
   occurred, so nothing in the conversation contained the real values).
   **Hypothesis**: the model attempted to compute a mean from
   its own (incorrect) guess at typical values rather than reading the
   file, since no real data was ever in its context — this is a tool
   *selection* failure that directly caused an answer-correctness
   failure, not two independent problems.

4. **`a2_direct_reasoning_antonym`** — "What is the opposite of hot?"
   `actual_tools: []` (no tool was called at all), yet the final answer
   read *"None of the documents or web search results provide
   information..."* — referencing a search that never happened.
   **Directly observed**: the model narrated tool use it did not
   perform. Whether this reflects context bleed from other tasks in the
   same run, a training-data artifact, or something else is a
   hypothesis this benchmark cannot distinguish; the fabricated
   narrative itself is not a hypothesis.

5. **RAG source correctness: 0/3.** Even the 2 RAG tasks marked
   `correct` overall (`h1`, `k2` — both got the *content* right, "R-454B")
   never included the literal string `rag_demo.md` in their final
   answer, despite the system prompt explicitly instructing citation.
   **System: correct (retrieval + content). Model: did not follow the
   citation-format instruction**, a distinct failure mode from getting
   the fact wrong — this benchmark's `source_cited` check exists
   specifically to catch it separately from `answer_correct`, and here
   it did.

6. **Tool-failure-handling: 3/3 handled gracefully.** Missing file,
   malformed JSON, and empty search results all produced a real tool
   failure (or honest empty result) followed by a clear, non-fabricating
   explanation from the model, with zero crashes. The only 2 failed
   tool executions in the entire run were these deliberate test cases —
   real robustness confirmation, not just an assumption carried over
   from Phase 3's unit tests.

## Reproducibility

Each run (`scripts/run_evaluation.py`) records: UTC timestamp, git
commit (`git rev-parse HEAD`, or `null` if this isn't a git repository or
the command fails — never fabricated), provider (`"Ollama"`), model
name, embedding model, benchmark version, task count, environment
(`platform.python_version()`, `platform.platform()`), and the run's
configuration (context limits, RAG settings). Written to
`evaluation_results/run_<timestamp>.json` (full raw results + summary)
and `evaluation_results/latest_summary.json` (summary + metadata only,
for quick reference without the full per-task detail).

**Isolated storage, real source documents.** Each run builds the
production `Agent` against a *fresh* SQLite DB + FAISS index under
`evaluation_results/_eval_run_data_<timestamp>/`, so results don't
depend on or pollute whatever a live CLI session has accumulated. The
*source* documents for RAG tasks still come from the real,
version-controlled `data/documents/` — only the resulting index/metadata
is per-run. Re-ingestion is cheap (measured ~0.15s in Phase 5B), so a
fresh index per run is the simplest way to keep results reproducible.

**Long-term memory is intentionally shared across all tasks within one
run** (not reset per task) — this mirrors how the real app behaves (one
person's memory store accumulates over time) and lets `context_heavy`/
distractor-memory tasks be realistic. Task *order* in the benchmark file
therefore has a small effect on later tasks' available memory context;
each memory-dependent task's own `setup` still adds everything it
specifically needs, so this doesn't break individual task correctness,
but it's a deliberate deviation from fully task-isolated evaluation,
noted here rather than silently assumed away. Conversation history
*is* isolated — every task gets its own fresh session.

## Known limitations

- **Single-run baseline.** One complete run was performed for this
  phase (`Run enough trials... one complete run is acceptable if time is
  limited` — Phase 6 instructions). `qwen2.5:3b-instruct`'s outputs are
  not perfectly deterministic even at fixed settings; a single run's
  per-task pass/fail should be read as one sample, not a stable rate.
  Category-level and metric-level aggregates over 29 tasks are more
  informative than any single task's result.
- **`web_search` tasks are open-ended by necessity** — live search
  results (or their absence) vary run to run; only tool selection is
  auto-checked, result quality is for manual review.
- **`expected_context_contains` is a text-presence check, not a
  semantic one.** It confirms the right words were sent to the model; it
  cannot confirm the model *read* them (that's exactly what
  `context_failure` vs. `correct` distinguishes downstream).
- **RAG retrieval latency is not broken into embedding vs. search
  vs. DB-join time** — see Metrics above.
- **Long-term memory isn't task-isolated** (by design, see
  Reproducibility above) — a systematic bug in cross-task memory
  isolation would not be caught by this benchmark.
- **This framework does not optimize anything.** Per the Phase 6
  instructions, no agent behavior was changed based on these results.
  Findings are recorded and classified for a future optimization phase
  to prioritize, not acted on here.

## V1.1: reliability pass results

A separate, human-approved V1.1 pass (after Phase 6, not part of it)
made four targeted, deterministic changes to `Agent`/`LocalContextManager`/
`SQLiteMemoryStore` aimed directly at the failure patterns this same
unchanged benchmark had found: hallucinated tool-use claims, tools
offered alongside authoritative memory/RAG context, a fabrication path
through `python_analysis` instead of `file_tool`, and RAG citation never
being enforced. This benchmark itself, `app/evaluation/benchmark.json`,
was never modified. Two full runs exist beyond the V1.0 baseline:

- **Uncorrected V1.1** (first pass): `evaluation_results/run_20260822T213017Z.json`
- **Corrected V1.1** (after fixing a multi-step tool-chain regression
  found in that first pass, and a RAG-vs-file_tool substitution issue):
  `evaluation_results/run_20260822T215949Z.json` -- this is what
  `evaluation_results/latest_summary.json` now reflects. The V1.0
  baseline itself is preserved unchanged at
  `evaluation_results/v1.0_baseline_summary.json` (a snapshot taken
  before the first V1.1 run overwrote the shared `latest_summary.json`
  filename) and at its own original `run_20260822T141602Z.json`, both
  untouched by any V1.1 run.

| Metric | V1.0 | V1.1 (corrected) |
|---|---|---|
| Overall success | 75.0% (n=20) | **90.0%** (n=20) |
| Tool selection accuracy | 86.2% (n=29) | **93.1%** (n=29) |
| Unnecessary tool-call rate | 10.3% (n=29) | **6.9%** (n=29) |
| Tool execution success rate | 89.5% (n=19) | 88.9% (n=18) |
| Memory retrieval correctness | 100% (n=6) | 100% (n=6) |
| RAG recall@1 / recall@k | 100% / 100% | 100% / 100% |
| RAG source correctness | **0%** (n=3) | **100%** (n=3) |
| Deterministic answer correctness | 79.0% (n=19) | 94.7% (n=19) |
| Error rate | 0.0% (n=29) | 0.0% (n=29) |
| Avg iterations / latency | 1.66 / 13.4s | 1.62 / 12.6s |

`a2`, `d2`, `g2`, and `h2` -- the four concrete failures named in the
Failure analysis section above -- are all `correct` in the corrected
V1.1 run. One task regressed: `k1_context_heavy_memory_stress` was
`correct` in V1.0 but `unnecessary_tool` in corrected V1.1; inspection
of the raw record shows this took a code path unchanged by any V1.1
fix (memory + merely-relevant RAG, below V1.1's new authoritative-RAG
threshold), and this task has produced three different outcomes across
the three runs (V1.0, uncorrected V1.1, corrected V1.1) -- most
consistent with this specific `context_heavy` stress task's own
documented model-variance rather than a fix-induced regression, but
recorded here rather than explained away. Not acted on further this
pass.
