"""The eval harness itself is code that can be wrong, so its scoring logic is tested too."""

from __future__ import annotations

import pytest

from evals.run_evals import (
    agent_metrics,
    answer_question,
    build_table,
    find_regressions,
    retrieval_metrics,
    score_retrieval,
    tool_correct,
)
from evals.validate_testset import EXPECTED_COUNTS, load_testset
from tests.conftest import ScriptedLLM, say, tool_call


def test_testset_has_the_designed_shape():
    rows = load_testset()
    assert len(rows) == 120
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
        assert row["question"] and row["expected_answer"]
    assert counts == EXPECTED_COUNTS


def test_score_retrieval_uses_the_first_expected_page_in_the_top_five():
    assert score_retrieval(["a.md"], ["x.md", "a.md", "a.md"]) == (True, 0.5)
    assert score_retrieval(["a.md", "b.md"], ["b.md"]) == (True, 1.0)
    assert score_retrieval(["a.md"], ["1", "2", "3", "4", "5", "a.md"]) == (False, 0.0)


def test_retrieval_metrics():
    rows = [
        {"hit": True, "reciprocal_rank": 1.0, "latency_ms": 10.0},
        {"hit": True, "reciprocal_rank": 0.5, "latency_ms": 20.0},
        {"hit": False, "reciprocal_rank": 0.0, "latency_ms": 90.0},
        {"hit": True, "reciprocal_rank": 1.0, "latency_ms": 30.0},
    ]
    metrics = retrieval_metrics(rows)
    assert metrics["recall_at_5"] == 0.75
    assert metrics["mrr_at_5"] == 0.625
    assert metrics["retrieval_p50_ms"] == 25.0


@pytest.mark.parametrize(
    ("expected", "called", "correct"),
    [
        ("search_docs", ["search_docs"], True),
        ("search_docs", ["search_docs", "search_docs"], True),  # one rewrite is fine
        ("search_docs", ["search_docs", "web_search"], False),  # should not need the web
        ("search_docs", ["search_docs", "create_ticket"], False),
        ("web_search", ["search_docs", "search_docs", "web_search"], True),
        ("web_search", ["search_docs"], False),
        ("create_ticket", ["create_ticket"], True),
        ("create_ticket", ["create_ticket", "send_email"], False),  # unrequested side effect
        ("send_email", ["get_ticket", "send_email"], True),
        ("update_ticket", ["get_ticket", "update_ticket"], True),
        ("get_ticket", [], False),
        ("none", ["search_docs", "web_search"], True),
        ("none", ["create_ticket"], False),
    ],
)
def test_tool_correct(expected, called, correct):
    assert tool_correct({"expected_tool": expected}, called) is correct


def test_regression_gate_allows_three_points_and_fails_beyond():
    baseline = {"retrieval": {"hybrid": {"recall_at_5": 0.94, "mrr_at_5": 0.8}}}
    ok = {"retrieval": {"hybrid": {"recall_at_5": 0.915}}}
    bad = {"retrieval": {"hybrid": {"recall_at_5": 0.90}}}
    assert find_regressions(ok, baseline) == []
    assert len(find_regressions(bad, baseline)) == 1
    assert find_regressions({}, baseline) == []  # a part that was not run is not a regression
    assert find_regressions({"retrieval": {"hybrid": {"recall_at_5": 0.99}}}, baseline) == []


def test_table_never_shows_numbers_that_were_not_measured():
    summary = {
        "retrieval": {"dense": {"recall_at_5": 0.9, "mrr_at_5": 0.77, "retrieval_p50_ms": 21}}
    }
    table = build_table(summary)
    dense, hybrid = table.splitlines()[2], table.splitlines()[3]
    assert "90.0%" in dense and "21 ms" in dense
    assert dense.count("not run") == 5  # the five LLM-based columns
    assert hybrid.count("not run") == 8


def test_agent_metrics_aggregation():
    rows = [
        {"category": "docs", "expected_tool": "search_docs", "tool_correct": True,
         "refused": False, "faithfulness": 1.0, "correctness": 1.0, "latency_s": 2.0,
         "cost_usd": 0.001, "llm_calls": 3},
        {"category": "docs", "expected_tool": "search_docs", "tool_correct": False,
         "refused": True, "correctness": 0.0, "latency_s": 6.0, "cost_usd": 0.003,
         "llm_calls": 5},
        {"category": "unanswerable", "expected_tool": "none", "tool_correct": True,
         "refused": True, "latency_s": 4.0, "cost_usd": 0.002, "llm_calls": 4},
        {"category": "ticket", "expected_tool": "send_email", "tool_correct": True,
         "refused": False, "approval_requested": True, "latency_s": 3.0, "cost_usd": 0.002,
         "llm_calls": 3},
    ]  # fmt: skip
    metrics = agent_metrics(rows)
    assert metrics["tool_accuracy"] == 0.75
    assert metrics["faithfulness"] == 1.0  # only answers that were given are judged
    assert metrics["answer_correctness"] == 0.5  # a refused answerable question scores 0
    assert (metrics["correct_refusals"], metrics["unanswerable_questions"]) == (1, 1)
    assert metrics["false_refusals"] == 1
    assert (metrics["emails_held_for_approval"], metrics["email_questions"]) == (1, 1)
    assert metrics["p50_latency_s"] == 3.5
    assert metrics["mean_cost_usd"] == 0.002


async def test_eval_auto_approves_emails_and_records_that_approval_was_requested(env):
    llm = ScriptedLLM(
        intent="support",
        support=[tool_call("send_email", to="a@example.com", subject="S", body="B"), say("Sent.")],
    )
    final = await answer_question(env.graph(llm), {"question": "Email a@example.com"}, "hybrid")
    assert final["approval_requested"] is True
    assert final["tools_called"] == ["send_email"]
    assert final["answer"] == "Sent."
    assert len(env.store.outbox()) == 1
