# SupportDesk Agent

An agentic RAG support assistant for the FastAPI stack. It answers documentation questions with citations, falls back to web search when the docs fall short, refuses when nothing supports an answer, opens support tickets, and drafts emails that a human must approve before they are sent.

Built with LangGraph, MCP (FastMCP), Qdrant, FastAPI and Chainlit. Retrieval runs on local models, and the whole stack starts with `docker compose up`.

> **Status.** Every number below is measured, on the full 120-question set, with the agent running on a local 7B model (`qwen2.5:7b` through Ollama on an RTX 4060). Web search was not configured for the run, so all 20 web questions ended in refusals; see the notes under the table. There is no hosted demo yet.

## What it does

| | Feature | How |
|---|---|---|
| F-1 | Answers with inline citations | Every passage carries its page title, section and deep link |
| F-2 | Hybrid retrieval and reranking | BM25 + dense vectors fused in Qdrant, then a cross-encoder |
| F-3 | Web search fallback | Tavily, used only after the docs fail twice |
| F-4 | Support tickets | Create, look up and update, stored in Postgres |
| F-5 | Human-approved email | LangGraph interrupt; the MCP server verifies a signed approval |
| F-6 | Restorable memory | Per-session checkpoints in Postgres survive a restart |
| F-7 | Refusal | No supporting context means no answer |
| F-8 | Streaming UI | Tokens and tool steps over server-sent events |
| F-9 | Guardrails | Instructions inside retrieved text are stripped; emails and phone numbers are redacted from logs and traces |

## Architecture

```mermaid
flowchart TD
    UI["Chainlit chat UI"] -->|"SSE stream"| API["FastAPI /chat"]
    API --> AGENT["LangGraph agent"]
    AGENT <-->|"checkpoints"| PG[("Postgres")]
    AGENT -->|"MCP, streamable HTTP"| MCP["MCP server (FastMCP)"]
    MCP --> SD["search_docs"] --> QD[("Qdrant: dense + BM25")]
    SD --> RR["Cross-encoder reranker"]
    MCP --> WS["web_search"] --> TV["Tavily"]
    MCP --> TK["create / get / update_ticket"] --> PG
    MCP --> SE["send_email (signed approval required)"] --> RS["Resend"]
    AGENT -.->|"traces, tokens, cost"| LF["Langfuse"]
```

The agent is a state machine, not a free-running loop:

```mermaid
flowchart LR
    S((start)) --> route
    route -->|docs| retrieve --> grade
    grade -->|sufficient| answer --> E((end))
    grade -->|first miss| rewrite --> retrieve
    grade -->|second miss| web_search --> grade
    grade -->|web miss| refuse --> E
    answer -.->|model declines| web_search
    route -->|support| support
    support -->|tool calls| tools
    tools -->|other tools| support
    tools -->|send_email| approve["approve (human)"] --> act --> support
    support -->|done| E
    route -->|chat| chat --> E
```

## Knowledge base

Real public documentation, fetched at pinned commits by `supportdesk-ingest`:

<!-- KB_START -->
| Source | Pages | Chunks | Commit |
|---|---|---|---|
| [fastapi](https://github.com/fastapi/fastapi) | 147 | 1,184 | `0124309e` |
| [sqlmodel](https://github.com/fastapi/sqlmodel) | 61 | 648 | `1880c7c8` |
| [pydantic](https://github.com/pydantic/pydantic) | 58 | 819 | `25159a92` |
| [starlette](https://github.com/encode/starlette) | 24 | 211 | `3b1f01ec` |
| **Total** | **290** | **2,862** | |
<!-- KB_END -->

The parser is written for these docs rather than using a generic text splitter. It inlines the code examples that the docs include by reference, converts admonitions and API directives to prose, splits on headings without ever cutting a code block, and records each chunk's section anchor so citations are deep links.

## Evaluation

The test set has 120 hand-labelled questions in [evals/testset.jsonl](evals/testset.jsonl): 70 answerable from the docs, 20 that need web search, 20 ticket and email tasks, and 10 that cannot be answered. Each has a reference answer, the expected tool, and for docs questions the source page plus a phrase that must appear on it. [evals/validate_testset.py](evals/validate_testset.py) checks those labels against the ingested docs, so a label cannot point at a page that does not say what it claims.

Three retrieval configurations, same questions, same index:

<!-- EVAL_TABLE_START -->
| Configuration | Recall@5 | MRR@5 | Retrieval p50 | Faithfulness | Answer correctness | Tool accuracy | End-to-end p50 | Cost / query |
|---|---|---|---|---|---|---|---|---|
| Vector search only | 90.0% | 0.769 | 14 ms | 0.91 | 0.63 | 93.3% | 3.9 s | $0.00000 |
| Hybrid search (dense + BM25, RRF) | 94.3% | 0.774 | 66 ms | 0.94 | 0.63 | 90.8% | 3.8 s | $0.00000 |
| Hybrid + cross-encoder reranker | 95.7% | 0.814 | 737 ms | 0.96 | 0.66 | 94.2% | 5.0 s | $0.00000 |
<!-- EVAL_TABLE_END -->

What the agent numbers say (final configuration, hybrid + reranker):

| Target from the plan | Result | |
|---|---|---|
| Recall@5 at least 85% | 95.7% | met |
| Faithfulness at least 0.90 | 0.96 | met |
| Correct refusals at least 9 of 10 | 10 of 10 | met |
| Tool selection accuracy at least 95% | 94.2% | missed by one question |
| p50 response time at most 5 s | 5.0 s | borderline |

- **Answer correctness is 0.66 overall but 0.84 on documentation questions.** The gap is the 20 web questions: no `TAVILY_API_KEY` was set, so the web tool returned "not configured", the agent correctly refused all 20, and each scored 0. That row measures a missing key, not the agent.
- **The misses on documentation questions are false refusals.** 7 of 70 were refused: the 7B grader judged the retrieved passages insufficient, and with no web search available the agent declined. In 6 of the 7 the expected page was among the retrieved passages, so the grader was too strict; the seventh was a genuine retrieval miss. The agent never invented an answer, and it declined some it could have given.
- **Better retrieval gives better answers.** From vector-only to hybrid + reranker, faithfulness rises from 0.91 to 0.96 and correctness on documentation questions from 0.81 to 0.84. The differences are small and the sample is 70 questions.
- **The judge is the same 7B model as the agent.** A model grading its own answers is a weak judge, so treat faithfulness and correctness as indicative. Set `JUDGE_MODEL` to a stronger model to re-grade.
- **Email: 4 of 4 drafts were held for human approval, but only 2 of 4 tasks completed.** For "email the requester of ticket SD-1003" the model drafted to an address it had guessed instead of looking the ticket up. The agent rejects any recipient that did not come from the user or from a looked-up ticket, so those two drafts never reached the reviewer; the model then did not recover by calling `get_ticket`. The tool-accuracy metric counts these as correct tool choices, so it overstates the email tasks.
- **Cost is zero because the model is local.** A partial run on Gemini's free tier (73 questions before the 500 requests per day quota ran out) cost about $0.0015 per question at list price and scored 0.97 correctness on documentation questions; it is recorded in `evals/results/summary.json` but not in the table, because it is incomplete.
- End-to-end latency excludes rate-limit pacing and was measured with the GPU shared with another application.

What the retrieval numbers say, and what they do not:

- **Hybrid beats vector-only by 3 questions out of 70** (66 against 63). The questions it recovers are the ones that hinge on an exact identifier.
- **The reranker adds 1 more question and lifts MRR from 0.774 to 0.814**, so the right page is ranked higher more often. It costs about 0.7 s per query on CPU.
- **70 questions is a small sample.** One question is 1.4 points, so the gap between hybrid and hybrid + reranker is within noise. The reranker and candidate count were also chosen on this same set, so its row is slightly optimistic.
- **Labels were not adjusted after measuring.** All three configurations miss the same 3 questions. In 2 of them the top result is a different page that also answers the question (for example the `StaticFiles` reference page instead of the tutorial), and they still count as misses.
- Latency was measured on a 6-core desktop CPU (i5-12400F) with embedded Qdrant, while other jobs were running on the machine.

### Choosing the reranker

The original plan named `BAAI/bge-reranker-base`. Measured on this machine it took 7.6 s per query and scored below plain hybrid search, so it was replaced:

<!-- ABLATION_START -->
| Reranker | Candidates | Recall@5 | MRR@5 | Retrieval p50 | p95 |
|---|---|---|---|---|---|
| `jinaai/jina-reranker-v1-turbo-en` | 10 | 95.7% | 0.763 | 843 ms | 1259 ms |
| `Xenova/ms-marco-MiniLM-L-6-v2` | 10 | 95.7% | 0.814 | 894 ms | 1365 ms |
| `Xenova/ms-marco-MiniLM-L-12-v2` | 10 | 94.3% | 0.811 | 1333 ms | 1596 ms |
| `jinaai/jina-reranker-v1-turbo-en` | 20 | 92.9% | 0.747 | 1509 ms | 1921 ms |
| `Xenova/ms-marco-MiniLM-L-6-v2` | 20 | 94.3% | 0.768 | 1648 ms | 2908 ms |
| `Xenova/ms-marco-MiniLM-L-12-v2` | 20 | 92.9% | 0.774 | 2646 ms | 5325 ms |
| `BAAI/bge-reranker-base` | 10 | 92.9% | 0.775 | 4673 ms | 6269 ms |
| `BAAI/bge-reranker-base` | 20 | 92.9% | 0.761 | 7578 ms | 16708 ms |
<!-- ABLATION_END -->

Two things stand out. At the same candidate count, the 278M-parameter model is about 5 times slower than the 22M-parameter one and scores lower here. And reranking 20 candidates instead of 10 never helped: it was worse for all three small models and no better for the large one. A likely reason, not verified, is that the extra candidates are near-duplicates from neighbouring pages, which gives the reranker more ways to be wrong.

The same configuration appears in both tables with slightly different latency (two separate runs on a busy machine); the scores are identical.

Metric definitions are in the docstring of [evals/run_evals.py](evals/run_evals.py). CI reruns the retrieval eval on every push and fails if a gated metric drops more than 3 points below [evals/results/baseline.json](evals/results/baseline.json).

```bash
python -m evals.run_evals retrieval    # Recall@5, MRR, latency. No API key needed.
python -m evals.run_evals agent        # faithfulness, correctness, tool accuracy, cost. Needs an LLM key; resumable.
python -m evals.run_evals report       # rewrites the table above from the recorded results
```

## Design decisions

**Why hybrid search.** Support questions mix natural language with exact identifiers such as `response_model_exclude_unset`. Dense vectors handle paraphrase, and BM25 handles the identifier that must match exactly. Qdrant fuses the two result lists with reciprocal rank fusion in one query.

**Why a reranker.** The first stage optimises for not missing the right passage among 20 candidates. A cross-encoder then reads the question and each candidate together, which is slower but better at ordering them. Here it mainly improves ranking (MRR) rather than recall, and the model was picked by measurement rather than by reputation; see the ablation above.

**Why grade before answering.** A model given weak context will usually still write a confident answer. The grading node decides whether the passages actually contain the answer. If not, the agent rewrites the query once, then tries the web, then refuses. The answering model can also decline, and its "insufficient context" marker is caught before it reaches the user.

**Why MCP.** The six tools live in a separate server and the agent discovers them at runtime with `list_tools`. The same server works unchanged with Claude Desktop or any other MCP client, and the agent has no tool code of its own to keep in sync.

**Why approval is enforced on the server.** A LangGraph interrupt pauses the agent before any email is sent. That alone protects only this one client. So when a human approves, the agent signs the exact recipient, subject and body with a shared secret, and `send_email` verifies that signature. A different MCP client, or a prompt-injected model, cannot send mail without it, and an approved draft cannot be altered afterwards. The approval token is also removed from the tool schema the model sees.

**Why three layers against prompt injection.** Retrieved text is untrusted. First, lines that read as instructions to the model are removed before the model sees them; the filter fires on none of the 2,862 real documentation chunks, so it costs nothing on clean input. It is a pattern filter and can be evaded, so second, the prompts fence retrieved text and declare it data. Third, the only irreversible tool needs the signed human approval described above, so a successful injection still cannot send an email.

**Why a state machine.** Routing, retrieval, grading and the approval gate are fixed edges, so the dangerous parts of the behaviour are testable without an LLM. The model only makes bounded decisions inside nodes.

## What went wrong

**The docs had no code in them.** FastAPI and SQLModel pull examples in with `{* ../../docs_src/app.py ln[1:9] *}`, so the first chunks were prose around missing code. The parser now resolves those includes from the repository, honours the line ranges, and expands a file only once per page, because the same example is often shown several times with different highlights.

**API reference pages were empty shells.** Pages such as `pydantic/api/config.md` are a single mkdocstrings directive that only becomes content when the site is built. They are now converted to a one-line summary and skipped if nothing else is on the page. Two test questions listed such a page as an acceptable source. The test set validator caught both.

**The planned reranker made things slower and no better.** `bge-reranker-base` over 20 candidates took 7.6 s per query on CPU, which alone breaks a 5 s response target, and its Recall@5 was below hybrid search without reranking. An ablation over four models and two candidate counts led to a model 12 times smaller and half as many candidates: about 0.7 s, with the best MRR of any configuration tried.

**The PII redactor was wrong in both directions.** The first phone pattern missed `+92 300 1234567` and a looser one redacted timestamps and IP addresses out of the logs. It now finds candidate digit runs and then filters by digit count, grouping, and date and IP shapes, with tests for both kinds of mistake.

## Run it

Needs Docker and an LLM: either a local model through [Ollama](https://ollama.com) or a hosted key (Gemini or Groq free tier).

```bash
cp .env.example .env        # choose the model: local Ollama, Gemini or Groq
docker compose up --build
```

Then open http://localhost:8080. The API docs are at http://localhost:8000/docs and the MCP server is at http://localhost:8001/mcp. If one of those ports is taken, set `UI_PORT`, `API_PORT` or `MCP_PORT` in `.env`.

The first start takes several minutes: it downloads the docs and the retrieval models and embeds about 2,900 chunks on CPU. Later starts reuse the volumes.

Optional keys in `.env`: `TAVILY_API_KEY` for web search, `RESEND_API_KEY` to really send approved emails (without it they are saved to an outbox table), and Langfuse keys for tracing.

### Without Docker

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev,tracing]"   # Windows: .venv\Scripts\pip
supportdesk-ingest                       # fetch docs, chunk, embed, index (embedded Qdrant)
supportdesk-mcp --warm-up                # terminal 1: MCP server on :8001
supportdesk-api                          # terminal 2: API on :8000
pytest                                   # runs without keys, models or network
```

The chat UI goes in its own environment, because Chainlit and the Langfuse SDK currently need different OpenTelemetry versions:

```bash
python -m venv .venv-ui && .venv-ui/bin/pip install "chainlit>=2.0" "opentelemetry-sdk<1.40" httpx
API_URL=http://localhost:8000 .venv-ui/bin/chainlit run ui/app.py --port 8080
```

Local runs use SQLite and an embedded on-disk Qdrant, so nothing else needs to be installed. Embedded Qdrant allows one process at a time, so stop the MCP server before running the evals, or point both at a Qdrant container with `QDRANT_URL`.

### Use the tools from another MCP client

```json
{ "mcpServers": { "supportdesk": { "url": "http://localhost:8001/mcp" } } }
```

## Project layout

```
supportdesk/
  ingestion/     fetch docs, parse MkDocs Markdown, chunk, index
  retrieval/     dense, hybrid and hybrid + rerank search over Qdrant
  mcp_server/    FastMCP server: six tools, ticket store
  agent/         LangGraph graph, prompts, LiteLLM client, MCP client
  api/           FastAPI app with SSE streaming
  guardrails.py  PII redaction, prompt-injection filter
  approval.py    signed human approvals
  tracing.py     optional Langfuse tracing
ui/              Chainlit chat UI
evals/           test set, validator, eval runner, recorded results
tests/           unit and end-to-end tests with a scripted LLM
```

## Stack

| Layer | Choice |
|---|---|
| Agent | LangGraph (state graph, interrupts, checkpoints) |
| Tools | MCP over streamable HTTP, FastMCP |
| LLM | Any LiteLLM model: local through Ollama, or Gemini / Groq |
| Embeddings | `BAAI/bge-small-en-v1.5`, local ONNX |
| Sparse | BM25 with IDF computed by Qdrant |
| Reranker | `Xenova/ms-marco-MiniLM-L-6-v2`, local ONNX |
| Vector DB | Qdrant |
| Database | Postgres (tickets, checkpoints); SQLite for local runs |
| API and UI | FastAPI with SSE, Chainlit |
| Tracing | Langfuse |
| Packaging and CI | Docker Compose, uv, GitHub Actions |
