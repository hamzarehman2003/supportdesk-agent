"""Check the test set against the ingested docs, so labels cannot silently rot.

For every question it verifies that:
* the category counts match the design (70 docs / 20 web / 20 ticket / 10 unanswerable)
* each expected source page exists in the knowledge base
* each ``evidence`` string really occurs on one of those pages

Run after ``supportdesk-ingest``:  python -m evals.validate_testset
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTSET = ROOT / "evals" / "testset.jsonl"
CHUNKS = ROOT / "data" / "chunks.jsonl"
EXPECTED_COUNTS = {"docs": 70, "web": 20, "ticket": 20, "unanswerable": 10}
TOOLS = {"search_docs", "web_search", "create_ticket", "get_ticket", "update_ticket",
         "send_email", "none"}  # fmt: skip


def load_testset(path: Path = TESTSET) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def validate() -> list[str]:
    pages: dict[str, str] = defaultdict(str)
    with CHUNKS.open(encoding="utf-8") as f:
        for line in f:
            chunk = json.loads(line)
            pages[chunk["page_path"]] += "\n" + chunk["text"]

    rows = load_testset()
    errors: list[str] = []
    counts = Counter(row["category"] for row in rows)
    if dict(counts) != EXPECTED_COUNTS:
        errors.append(f"category counts {dict(counts)} != {EXPECTED_COUNTS}")
    if len({row["id"] for row in rows}) != len(rows):
        errors.append("duplicate ids")

    for row in rows:
        if row["expected_tool"] not in TOOLS:
            errors.append(f"{row['id']}: unknown expected_tool {row['expected_tool']}")
        if row["category"] != "docs":
            continue
        if not row["source_pages"]:
            errors.append(f"{row['id']}: docs question without source_pages")
        for page in row["source_pages"]:
            if page not in pages:
                errors.append(f"{row['id']}: source page not in knowledge base: {page}")
        text = "\n".join(pages.get(page, "") for page in row["source_pages"]).lower()
        for evidence in row["evidence"]:
            if evidence.lower() not in text:
                errors.append(f"{row['id']}: evidence {evidence!r} not found on its source pages")
    return errors


if __name__ == "__main__":
    problems = validate()
    for problem in problems:
        print("FAIL", problem)
    print(f"{len(load_testset())} questions checked, {len(problems)} problems")
    sys.exit(1 if problems else 0)
