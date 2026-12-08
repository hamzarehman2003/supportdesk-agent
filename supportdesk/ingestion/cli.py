"""`supportdesk-ingest`: fetch the docs, chunk them and build the search index."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime

from supportdesk.config import ROOT, get_settings
from supportdesk.ingestion.fetch import fetch_source
from supportdesk.ingestion.parse import parse_source
from supportdesk.ingestion.sources import SOURCES

DATA = ROOT / "data"
MANIFEST = DATA / "manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-index", action="store_true", help="only fetch and chunk")
    parser.add_argument(
        "--if-empty", action="store_true", help="do nothing if the collection already has data"
    )
    args = parser.parse_args()
    settings = get_settings()

    if args.if_empty:
        from supportdesk.retrieval.engine import make_client

        client = make_client(settings)
        if client.collection_exists(settings.collection) and (
            client.count(settings.collection).count > 0
        ):
            print("Collection already populated; nothing to do.")
            return
        client.close()

    raw_dir = DATA / "raw"
    manifest: dict = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "embedding_model": settings.embedding_model,
        "sparse_model": settings.sparse_model,
        "sources": {},
    }
    all_chunks = []
    for source in SOURCES:
        print(f"Fetching {source.product} docs ...")
        commit = fetch_source(source, raw_dir)
        chunks, pages = parse_source(source, raw_dir)
        all_chunks.extend(chunks)
        manifest["sources"][source.name] = {
            "repo": source.repo,
            "commit": commit,
            "pages": pages,
            "chunks": len(chunks),
        }
        print(f"  {pages} pages -> {len(chunks)} chunks (commit {commit[:8]})")

    manifest["pages"] = sum(s["pages"] for s in manifest["sources"].values())
    manifest["chunks"] = len(all_chunks)
    print(f"Total: {manifest['pages']} pages, {manifest['chunks']} chunks")

    DATA.mkdir(exist_ok=True)
    with (DATA / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if args.skip_index:
        return

    from supportdesk.ingestion.index import build_index
    from supportdesk.retrieval.engine import Retriever

    print(f"Embedding with {settings.embedding_model} + {settings.sparse_model} ...")
    build_index(all_chunks, Retriever(settings))
    print("Index built.")


if __name__ == "__main__":
    sys.exit(main())
