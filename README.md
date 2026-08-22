# Personal AI Assistant — Local Agentic AI System

A **zero-cost, local-first AI assistant** built with Ollama, bounded tool use, persistent memory, local RAG, execution logging, and a reproducible evaluation framework.

The system is designed as a modular agent platform rather than a simple chatbot: the core agent depends on interfaces for models, tools, memory, context management, logging, and retrieval, allowing individual components to be replaced without rewriting the agent itself.

> **V1.0.0 — stable baseline**
>
> 309 automated tests · 29-task evaluation benchmark · 12 evaluation categories · local LLM inference · persistent memory · local RAG · tool execution

---

## V1 Status

The current V1 implementation includes:

- Local LLM inference through **Ollama**
- Interface-based LLM provider abstraction
- Bounded agent execution loop
- Rule-based task categorization/model routing
- Native LLM tool calling
- Tool registry and input validation
- Safe Python arithmetic/statistics analysis
- Sandboxed text/CSV/JSON/Markdown file analysis
- Experimental free web search
- Persistent conversation history
- Explicit long-term memory
- SQLite execution logging
- Deterministic context management
- Local semantic RAG
- Sentence-Transformer embeddings
- Persistent FAISS vector search
- TXT/MD/CSV/JSON/PDF document ingestion
- Source-aware RAG context
- Reproducible evaluation benchmark
- Failure taxonomy and diagnostic agent state
- Security boundaries and documented limitations
- 309 automated tests

The V1 is intentionally **local-first and zero-cost**. No OpenAI, Anthropic, Gemini, paid search API, cloud embedding API, or paid vector database is required.

---

# Key Results

The system was evaluated using the real production `Agent` and the local model `qwen2.5:3b-instruct` through Ollama.

| Metric | Result |
|---|---:|
| Automated tests | **309 passed** |
| Evaluation tasks | **29** |
| Evaluation categories | **12** |
| Tool-selection accuracy | **86.2%** |
| Overall success | **75.0%** (n=20) |
| Memory retrieval correctness | **100%** (n=6) |
| RAG recall@1 | **100%** (n=3) |
| RAG recall@k | **100%** (n=4) |
| RAG source correctness | **0%** (n=3) |
| Tool execution success | **89.5%** (n=19) |
| Crash/timeout error rate | **0.0%** (n=29) |
| Average iterations | **1.66** |
| Average end-to-end latency | **13.4 s** |
| Average tool execution latency | **0.085 s** |
| Average RAG retrieval latency | **0.41 s** |

These are **V1 baseline measurements on the tested CPU-only system**, not general claims about the underlying model.

### Important evaluation finding

One of the most useful findings was that **system correctness and model answer correctness are not the same thing**.

The memory and RAG systems successfully retrieved and injected the expected information in the benchmark cases checked. However, the 3B model sometimes failed to use that context correctly.

For example:

- RAG retrieved the correct document chunk, but the model called `web_search` instead of using the retrieved information.
- Correct long-term memory was present in the prompt, but the model sometimes ignored it.
- A CSV calculation task caused the model to skip `file_tool` and produce an incorrect value using `python_analysis`.
- RAG source attribution was **0/3**, despite the underlying retrieval being correct.

This distinction is explicitly measured in the evaluation framework rather than hidden behind final-answer accuracy.

See [`docs/evaluation.md`](docs/evaluation.md) for methodology, raw results, and the failure taxonomy.

---

# Demo

## Tool use

```text
you> What is 823 * 47?

assistant> The product of 823 times 47 is 38,681.
