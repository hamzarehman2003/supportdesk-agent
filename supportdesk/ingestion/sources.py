"""The documentation sets that make up the knowledge base.

All four are open-source Markdown docs for one product family (the FastAPI stack),
so a single support desk over them is a realistic scenario.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    name: str  # short id, used as the page-path prefix
    product: str  # display name used in citations and chunk headers
    repo: str
    sparse_paths: tuple[str, ...]  # only these directories are checked out
    docs_dir: str  # Markdown root, relative to the repo root
    base_url: str
    exclude: tuple[str, ...] = ()  # page paths (relative to docs_dir) to skip


SOURCES: tuple[Source, ...] = (
    Source(
        name="fastapi",
        product="FastAPI",
        repo="https://github.com/fastapi/fastapi.git",
        sparse_paths=("docs/en", "docs_src"),
        docs_dir="docs/en/docs",
        base_url="https://fastapi.tiangolo.com/",
        # release-notes.md is a 750 KB changelog that would swamp the index.
        exclude=("release-notes.md", "_llm-test.md"),
    ),
    Source(
        name="sqlmodel",
        product="SQLModel",
        repo="https://github.com/fastapi/sqlmodel.git",
        sparse_paths=("docs", "docs_src"),
        docs_dir="docs",
        base_url="https://sqlmodel.tiangolo.com/",
        exclude=("release-notes.md",),
    ),
    Source(
        name="pydantic",
        product="Pydantic",
        repo="https://github.com/pydantic/pydantic.git",
        sparse_paths=("docs",),
        docs_dir="docs",
        base_url="https://docs.pydantic.dev/latest/",
        exclude=("pydantic_people.md",),
    ),
    Source(
        name="starlette",
        product="Starlette",
        repo="https://github.com/encode/starlette.git",
        sparse_paths=("docs",),
        docs_dir="docs",
        base_url="https://starlette.dev/",
        exclude=("release-notes.md",),
    ),
)
