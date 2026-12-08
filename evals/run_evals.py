"""Evaluation harness.

    python -m evals.run_evals retrieval          # no API key needed
    python -m evals.run_evals agent              # needs an LLM key; resumable
    python -m evals.run_evals report             # write summary.md and update the README table
    python -m evals.run_evals check              # fail if a metric dropped > 3 points vs baseline

Metrics
* Recall@5            the expected source page is among the pages of the top 5 passages
* MRR@5               mean reciprocal rank of the first passage from an expected page
* Faithfulness        share of the answer's claims that the retrieved passages support
                      (same definition as RAGAS faithfulness, scored by a judge model)
* Answer correctness  judge model compares the answer with the reference: 1 / 0.5 / 0
* Tool accuracy       the expected tool was used and no unexpected side-effect tool was
* Correct refusals    unanswerable questions that ended in a refusal
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import statistics
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from evals.validate_testset import load_testset

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "evals" / "results"
RUNS = RESULTS / "runs"
SUMMARY = RESULTS / "summary.json"
BASELINE = RESULTS / "baseline.json"
README = ROOT / "README.md"

MODES = ("dense", "hybrid", "hybrid_rerank")
MODE_LABELS = {
    "dense": "Vector search only",
    "hybrid": "Hybrid search (dense + BM25, RRF)",
    "hybrid_rerank": "Hybrid + cross-encoder reranker",
}
SIDE_EFFECT_TOOLS = {"create_ticket", "update_ticket", "send_email"}
GATED_METRICS = ("recall_at_5", "faithfulness", "answer_correctness", "tool_accuracy")
MAX_DROP_POINTS = 3.0

SEED_TICKETS = [
    ("CORS error from React frontend", "Browser blocks requests from localhost:3000.",
     "maria@example.com", "normal", "open"),
    ("Docker container exits on startup", "Container stops right after start, no logs.",
     "tom@example.com", "high", "in_progress"),
    ("JWT tokens expire too early", "Tokens expire after one minute instead of thirty.",
     "aisha@example.com", "normal", "resolved"),
    ("SQLModel relationship not loading", "hero.team is None after a commit.",
     "chen@example.com", "normal", "open"),
]  # fmt: skip


# --------------------------------------------------------------------- helpers
def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[index]


def load_summary() -> dict:
    return json.loads(SUMMARY.read_text(encoding="utf-8")) if SUMMARY.exists() else {}


def save_summary(summary: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def environment() -> dict:
    return {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "machine": platform.processor() or platform.machine(),
        "python": platform.python_version(),
    }


# ------------------------------------------------------------- retrieval eval
def retrieval_metrics(rows: list[dict]) -> dict:
    """Aggregate per-question retrieval results into Recall@5, MRR@5 and latency."""
    return {
        "questions": len(rows),
        "recall_at_5": round(sum(r["hit"] for r in rows) / len(rows), 4),
        "mrr_at_5": round(sum(r["reciprocal_rank"] for r in rows) / len(rows), 4),
        "retrieval_p50_ms": round(statistics.median(r["latency_ms"] for r in rows), 1),
        "retrieval_p95_ms": round(percentile([r["latency_ms"] for r in rows], 95), 1),
    }


def score_retrieval(expected_pages: list[str], retrieved_pages: list[str]) -> tuple[bool, float]:
    for rank, page in enumerate(retrieved_pages[:5], start=1):
        if page in expected_pages:
            return True, 1.0 / rank
    return False, 0.0


def run_retrieval(modes: list[str]) -> None:
    from supportdesk.config import get_settings
    from supportdesk.retrieval.engine import Retriever

    settings = get_settings()
    retriever = Retriever(settings)
    questions = [q for q in load_testset() if q["category"] == "docs"]
    summary = load_summary()
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    summary["knowledge_base"] = {
        "pages": manifest["pages"],
        "chunks": manifest["chunks"],
        "sources": {k: v["commit"][:8] for k, v in manifest["sources"].items()},
    }
    summary.setdefault("retrieval", {})
    RUNS.mkdir(parents=True, exist_ok=True)

    for mode in modes:
        retriever.warm_up(mode)
        retriever.search("warm up query", mode=mode)  # first call pays one-off setup costs
        rows = []
        for q in questions:
            started = time.perf_counter()
            hits = retriever.search(q["question"], mode=mode, top_k=5)
            latency_ms = (time.perf_counter() - started) * 1000
            pages = [h.page_path for h in hits]
            hit, rr = score_retrieval(q["source_pages"], pages)
            rows.append({"id": q["id"], "hit": hit, "reciprocal_rank": rr,
                         "latency_ms": round(latency_ms, 1), "retrieved_pages": pages})  # fmt: skip
        (RUNS / f"retrieval_{mode}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        metrics = retrieval_metrics(rows)
        summary["retrieval"][mode] = {**metrics, **environment(),
                                      "embedding_model": settings.embedding_model,
                                      "reranker_model": settings.reranker_model,
                                      "candidate_k": settings.candidate_k}  # fmt: skip
        misses = [r["id"] for r in rows if not r["hit"]]
        print(f"{mode:14} recall@5={metrics['recall_at_5']:.3f} mrr@5={metrics['mrr_at_5']:.3f} "
              f"p50={metrics['retrieval_p50_ms']:.0f}ms p95={metrics['retrieval_p95_ms']:.0f}ms "
              f"misses={misses}")  # fmt: skip
    save_summary(summary)


def run_rerankers(models: list[str], candidates: list[int]) -> None:
    """Ablation: quality against latency for different rerankers and candidate counts."""
    from supportdesk.config import get_settings
    from supportdesk.retrieval.engine import Retriever, make_client

    base = get_settings()
    client = make_client(base)  # one shared client: embedded Qdrant is single-process
    questions = [q for q in load_testset() if q["category"] == "docs"]
    summary = load_summary()
    results = summary.setdefault("reranker_ablation", {})
    for model in models:
        for candidate_k in candidates:
            settings = base.model_copy(update={"reranker_model": model, "candidate_k": candidate_k})
            retriever = Retriever(settings, client=client)
            retriever.warm_up("hybrid_rerank")
            retriever.search("warm up query", mode="hybrid_rerank")
            rows = []
            for q in questions:
                started = time.perf_counter()
                hits = retriever.search(q["question"], mode="hybrid_rerank", top_k=5)
                latency_ms = (time.perf_counter() - started) * 1000
                hit, rr = score_retrieval(q["source_pages"], [h.page_path for h in hits])
                rows.append({"hit": hit, "reciprocal_rank": rr, "latency_ms": latency_ms})
            metrics = retrieval_metrics(rows)
            results[f"{model} @ {candidate_k}"] = {
                "reranker_model": model, "candidate_k": candidate_k, **metrics, **environment(),
            }  # fmt: skip
            save_summary(summary)
            print(f"{model:36} k={candidate_k:<3} recall@5={metrics['recall_at_5']:.3f} "
                  f"mrr@5={metrics['mrr_at_5']:.3f} p50={metrics['retrieval_p50_ms']:.0f}ms "
                  f"p95={metrics['retrieval_p95_ms']:.0f}ms")  # fmt: skip


# ----------------------------------------------------------------- agent eval
FAITHFULNESS_JUDGE = """You check whether an answer is supported by source passages.

Split the answer into its separate factual claims (ignore citations markers and pleasantries).
For each claim decide whether the passages support it.

Reply with JSON only: {"claims": [{"claim": "...", "supported": true or false}]}"""

CORRECTNESS_JUDGE = """You grade a support answer against a reference answer.

Score 1 if the answer conveys the same key facts as the reference (wording may differ and
extra correct detail is fine). Score 0.5 if it is partly right but misses or blurs a key
fact. Score 0 if it is wrong, contradicts the reference, or does not answer.

Reply with JSON only: {"score": 1, 0.5 or 0, "reason": "one short sentence"}"""


def tool_correct(question: dict, tools_called: list[str]) -> bool:
    expected = question["expected_tool"]
    called = set(tools_called)
    if expected == "none":
        return not (called & SIDE_EFFECT_TOOLS)
    if expected not in called:
        return False
    if expected == "search_docs":  # a docs question must be solved from the docs
        return "web_search" not in called and not (called & SIDE_EFFECT_TOOLS)
    if expected == "web_search":
        return not (called & SIDE_EFFECT_TOOLS)
    return not ((called & SIDE_EFFECT_TOOLS) - {expected})


async def judge_faithfulness(judge, answer: str, contexts: list[str]) -> float | None:
    from supportdesk.agent.llm import parse_json

    passages = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, start=1))
    result = await judge.complete(
        [{"role": "system", "content": FAITHFULNESS_JUDGE},
         {"role": "user", "content": f"Passages:\n{passages}\n\nAnswer:\n{answer}"}],
        json_mode=True,
    )  # fmt: skip
    claims = parse_json(result.content).get("claims") or []
    if not claims:
        return None
    return sum(1 for c in claims if c.get("supported") is True) / len(claims)


async def judge_correctness(judge, question: dict, answer: str) -> float | None:
    from supportdesk.agent.llm import parse_json

    result = await judge.complete(
        [{"role": "system", "content": CORRECTNESS_JUDGE},
         {"role": "user", "content": f"Question: {question['question']}\n\n"
                                     f"Reference answer: {question['expected_answer']}\n\n"
                                     f"Answer to grade: {answer}"}],
        json_mode=True,
    )  # fmt: skip
    try:
        return min(1.0, max(0.0, float(parse_json(result.content).get("score"))))
    except (TypeError, ValueError):
        return None


TRANSIENT_ERRORS = ("RateLimitError", "ServiceUnavailableError", "InternalServerError",
                    "Timeout", "APIConnectionError", "MidStreamFallbackError")  # fmt: skip


class PatientLLM:
    """Retries a call when the provider is rate limited or overloaded.

    Free tiers throttle per minute, so an eval run needs to wait rather than fail. The
    time lost to failed attempts and waiting is added to `paced_s`, which keeps it out
    of the reported latency: it measures the free tier, not the system.
    """

    def __init__(self, inner, attempts: int = 8, log=print):
        self.inner = inner
        self.attempts = attempts
        self.log = log
        self.lost_s = 0.0
        self.retries = 0

    @property
    def paced_s(self) -> float:
        return getattr(self.inner, "paced_s", 0.0) + self.lost_s

    async def complete(self, messages, **kwargs):
        for attempt in range(1, self.attempts + 1):
            started = time.perf_counter()
            try:
                return await self.inner.complete(messages, **kwargs)
            except Exception as exc:
                if type(exc).__name__ not in TRANSIENT_ERRORS or attempt == self.attempts:
                    raise
                wait = min(30 * attempt, 120)
                self.log(f"    {type(exc).__name__}; retrying in {wait}s ({attempt})")
                await asyncio.sleep(wait)
                self.retries += 1
                self.lost_s += time.perf_counter() - started


async def answer_question(graph, question: dict, mode: str, llm=None) -> dict:
    """Run one test question through the agent, auto-approving any email draft.

    Pass the `llm` client so that time spent in rate-limit pacing (an artefact of running
    on a free tier, not of the system) is excluded from the reported latency.
    """
    from supportdesk.agent.runner import run_turn

    paced_before = getattr(llm, "paced_s", 0.0)

    session = f"eval-{uuid.uuid4().hex[:10]}"
    final: dict = {}
    async for event in run_turn(graph, session, message=question["question"],
                                retrieval_mode=mode):  # fmt: skip
        final = event
    latency = final["latency_s"]
    approval_requested = final["awaiting_approval"]
    if approval_requested:
        async for event in run_turn(graph, session, resume={"approved": True}):
            final = event
        latency += final["latency_s"]
    latency -= getattr(llm, "paced_s", 0.0) - paced_before
    return {**final, "latency_s": round(latency, 3), "approval_requested": approval_requested}


def agent_metrics(rows: list[dict]) -> dict:
    """Aggregate per-question agent results. `rows` may cover any subset of categories."""

    def mean(values: list[float]) -> float | None:
        values = [v for v in values if v is not None]
        return round(sum(values) / len(values), 4) if values else None

    unanswerable = [r for r in rows if r["category"] == "unanswerable"]
    emails = [r for r in rows if r["expected_tool"] == "send_email"]
    return {
        "questions": len(rows),
        "faithfulness": mean([r.get("faithfulness") for r in rows]),
        "answer_correctness": mean([r.get("correctness") for r in rows]),
        "tool_accuracy": mean([float(r["tool_correct"]) for r in rows]),
        "correct_refusals": sum(r["refused"] for r in unanswerable),
        "unanswerable_questions": len(unanswerable),
        "false_refusals": sum(r["refused"] for r in rows if r["category"] in ("docs", "web")),
        "emails_held_for_approval": sum(bool(r.get("approval_requested")) for r in emails),
        "email_questions": len(emails),
        "p50_latency_s": round(statistics.median(r["latency_s"] for r in rows), 2),
        "p95_latency_s": round(percentile([r["latency_s"] for r in rows], 95), 2),
        "mean_cost_usd": round(sum(r["cost_usd"] for r in rows) / len(rows), 6),
        "mean_llm_calls": round(sum(r["llm_calls"] for r in rows) / len(rows), 2),
        "errors": sum(1 for r in rows if r.get("error")),
    }


async def run_agent(modes: list[str], categories: list[str] | None, limit: int | None) -> None:
    from langgraph.checkpoint.memory import InMemorySaver

    from supportdesk.agent.graph import build_graph
    from supportdesk.agent.llm import LiteLLMClient
    from supportdesk.agent.mcp_client import MCPTools
    from supportdesk.config import get_settings
    from supportdesk.mcp_server.server import create_server
    from supportdesk.mcp_server.store import TicketStore
    from supportdesk.retrieval.engine import Retriever

    settings = get_settings()
    retriever = Retriever(settings)
    llm = PatientLLM(LiteLLMClient(settings))
    judge = PatientLLM(LiteLLMClient(settings, model=settings.judge_model or settings.llm_model))
    questions = [q for q in load_testset() if not categories or q["category"] in categories]
    if limit:
        questions = questions[:limit]
    RUNS.mkdir(parents=True, exist_ok=True)
    summary = load_summary()
    summary.setdefault("agent", {})

    for mode in modes:
        retriever.warm_up(mode)
        path = RUNS / f"agent_{mode}.jsonl"
        done: dict[str, dict] = {}
        if path.exists():  # resume: free tiers have daily caps, so runs can span several days
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if not row.get("error"):
                    done[row["id"]] = row
        with path.open("w", encoding="utf-8") as out:
            for row in done.values():
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            for index, q in enumerate(questions, start=1):
                if q["id"] in done:
                    continue
                # Fresh, identically seeded ticket database per question: no cross-talk.
                store = TicketStore("sqlite:///:memory:")
                for subject, description, email, priority, status in SEED_TICKETS:
                    ticket = store.create(subject, description, email, priority)
                    store.update(ticket["ticket_id"], status=status)
                server = create_server(settings, retriever=retriever, store=store)
                graph = build_graph(llm, MCPTools(server), settings, InMemorySaver())
                row = {"id": q["id"], "category": q["category"],
                       "expected_tool": q["expected_tool"]}  # fmt: skip
                try:
                    final = await answer_question(graph, q, mode, llm)
                    row.update({
                        "answer": final["answer"], "tools_called": final["tools_called"],
                        "refused": final["refused"], "doc_source": final["doc_source"],
                        "approval_requested": final["approval_requested"],
                        "email_status": final["email_status"], "latency_s": final["latency_s"],
                        "first_token_s": final["first_token_s"], "cost_usd": final["cost_usd"],
                        "llm_calls": final["llm_calls"],
                        "context_pages": final["context_pages"],
                        "tool_correct": tool_correct(q, final["tools_called"]),
                    })  # fmt: skip
                    if q["category"] in ("docs", "web"):
                        if final["refused"] or not final["answer"]:
                            row["correctness"] = 0.0
                        else:
                            row["faithfulness"] = await judge_faithfulness(
                                judge, final["answer"], final["contexts"]
                            )
                            row["correctness"] = await judge_correctness(judge, q, final["answer"])
                except Exception as exc:  # keep going; failed questions are retried on resume
                    row["error"] = f"{type(exc).__name__}: {' '.join(str(exc).split())[:400]}"
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                if not row.get("error"):
                    done[q["id"]] = row
                status = row.get("error") or ("ok" if row["tool_correct"] else "WRONG TOOL")
                print(f"[{mode}] {index}/{len(questions)} {q['id']}: {status}")

        rows = [done[q["id"]] for q in questions if q["id"] in done]
        if rows:
            summary["agent"][mode] = {**agent_metrics(rows), **environment(),
                                      "llm_model": settings.llm_model,
                                      "judge_model": settings.judge_model or settings.llm_model,
                                      "complete": len(rows) == len(load_testset())}  # fmt: skip
            save_summary(summary)
            print(json.dumps(summary["agent"][mode], indent=2))


def summarize_agent() -> None:
    """Recompute the agent summary from the recorded per-question rows (no LLM calls).

    Useful when a run stopped part-way, for example on a free tier's daily quota.
    """
    from supportdesk.config import get_settings

    settings = get_settings()
    total = len(load_testset())
    summary = load_summary()
    summary.setdefault("agent", {})
    for mode in MODES:
        path = RUNS / f"agent_{mode}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        rows = [row for row in rows if not row.get("error")]
        if not rows:
            continue
        counts: dict[str, int] = {}
        for row in rows:
            counts[row["category"]] = counts.get(row["category"], 0) + 1
        summary["agent"][mode] = {
            **agent_metrics(rows),
            **environment(),
            "llm_model": settings.llm_model,
            "judge_model": settings.judge_model or settings.llm_model,
            "questions_by_category": counts,
            "complete": len(rows) == total,
        }
        print(mode, json.dumps(summary["agent"][mode], indent=2))
    save_summary(summary)


# --------------------------------------------------------------------- report
def _cell(value, fmt: str) -> str:
    return "not run" if value is None else fmt.format(value)


def build_table(summary: dict) -> str:
    lines = [
        "| Configuration | Recall@5 | MRR@5 | Retrieval p50 | Faithfulness | Answer correctness "
        "| Tool accuracy | End-to-end p50 | Cost / query |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for mode in MODES:
        r = summary.get("retrieval", {}).get(mode, {})
        a = summary.get("agent", {}).get(mode, {})
        if not a.get("complete"):
            a = {} if not a else {**a, "partial": True}
        mark = " (partial)" if a.get("partial") else ""
        pct = "{:.1%}"
        lines.append(
            f"| {MODE_LABELS[mode]} "
            f"| {_cell(r.get('recall_at_5'), pct)} "
            f"| {_cell(r.get('mrr_at_5'), '{:.3f}')} "
            f"| {_cell(r.get('retrieval_p50_ms'), '{:.0f} ms')} "
            f"| {_cell(a.get('faithfulness'), '{:.2f}')}{mark} "
            f"| {_cell(a.get('answer_correctness'), '{:.2f}')}{mark} "
            f"| {_cell(a.get('tool_accuracy'), pct)}{mark} "
            f"| {_cell(a.get('p50_latency_s'), '{:.1f} s')}{mark} "
            f"| {_cell(a.get('mean_cost_usd'), '${:.5f}')}{mark} |"
        )
    return "\n".join(lines)


def build_kb_table(summary: dict) -> str:
    manifest_path = ROOT / "data" / "manifest.json"
    if not manifest_path.exists():
        return ""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    lines = ["| Source | Pages | Chunks | Commit |", "|---|---|---|---|"]
    for name, source in manifest["sources"].items():
        repo = source["repo"].removesuffix(".git")
        lines.append(
            f"| [{name}]({repo}) | {source['pages']} | {source['chunks']:,} "
            f"| `{source['commit'][:8]}` |"
        )
    lines.append(f"| **Total** | **{manifest['pages']}** | **{manifest['chunks']:,}** | |")
    return "\n".join(lines)


def build_ablation_table(summary: dict) -> str:
    rows = summary.get("reranker_ablation", {})
    if not rows:
        return ""
    lines = [
        "| Reranker | Candidates | Recall@5 | MRR@5 | Retrieval p50 | p95 |",
        "|---|---|---|---|---|---|",
    ]
    for row in sorted(rows.values(), key=lambda r: r["retrieval_p50_ms"]):
        lines.append(
            f"| `{row['reranker_model']}` | {row['candidate_k']} | {row['recall_at_5']:.1%} "
            f"| {row['mrr_at_5']:.3f} | {row['retrieval_p50_ms']:.0f} ms "
            f"| {row['retrieval_p95_ms']:.0f} ms |"
        )
    return "\n".join(lines)


def replace_block(text: str, name: str, content: str) -> str:
    start, end = f"<!-- {name}_START -->", f"<!-- {name}_END -->"
    if not content or start not in text or end not in text:
        return text
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{start}\n{content}\n{end}{tail}"


def run_report() -> None:
    summary = load_summary()
    table = build_table(summary)
    (RESULTS / "summary.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    if README.exists():
        text = README.read_text(encoding="utf-8")
        text = replace_block(text, "EVAL_TABLE", table)
        text = replace_block(text, "KB", build_kb_table(summary))
        text = replace_block(text, "ABLATION", build_ablation_table(summary))
        README.write_text(text, encoding="utf-8")
        print("README tables updated.")


# ------------------------------------------------------------ regression gate
def find_regressions(current: dict, baseline: dict) -> list[str]:
    problems = []
    for section in ("retrieval", "agent"):
        for mode, base in baseline.get(section, {}).items():
            now = current.get(section, {}).get(mode)
            if now is None:
                continue  # that part of the eval was not run this time
            for metric in GATED_METRICS:
                old, new = base.get(metric), now.get(metric)
                if old is None or new is None:
                    continue
                drop = (old - new) * 100
                if drop > MAX_DROP_POINTS:
                    problems.append(f"{section}/{mode}/{metric}: {old:.3f} -> {new:.3f} "
                                    f"(-{drop:.1f} points)")  # fmt: skip
    return problems


def run_check(update: bool) -> int:
    current = load_summary()
    if update or not BASELINE.exists():
        BASELINE.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        print("Baseline recorded.")
        return 0
    problems = find_regressions(current, json.loads(BASELINE.read_text(encoding="utf-8")))
    for problem in problems:
        print("REGRESSION", problem)
    print("No regression." if not problems else f"{len(problems)} metric(s) regressed.")
    return 1 if problems else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("retrieval", "agent"):
        p = sub.add_parser(name)
        p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
        if name == "agent":
            p.add_argument("--categories", nargs="+",
                           choices=("docs", "web", "ticket", "unanswerable"))  # fmt: skip
            p.add_argument("--limit", type=int)
    sub.add_parser("report")
    sub.add_parser("summarize")
    sub.add_parser("check").add_argument("--update-baseline", action="store_true")
    ablation = sub.add_parser("rerankers")
    ablation.add_argument("--models", nargs="+", required=True)
    ablation.add_argument("--candidates", nargs="+", type=int, default=[20])
    args = parser.parse_args()

    if args.command == "retrieval":
        run_retrieval(args.modes)
    elif args.command == "summarize":
        summarize_agent()
    elif args.command == "rerankers":
        run_rerankers(args.models, args.candidates)
    elif args.command == "agent":
        asyncio.run(run_agent(args.modes, args.categories, args.limit))
    elif args.command == "report":
        run_report()
    elif args.command == "check":
        return run_check(args.update_baseline)
    return 0


if __name__ == "__main__":
    sys.exit(main())
