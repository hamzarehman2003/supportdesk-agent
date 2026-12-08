"""Download the documentation sources with shallow, sparse git clones."""

from __future__ import annotations

import subprocess
from pathlib import Path

from supportdesk.ingestion.sources import Source


def _git(*args: str, cwd: Path | None = None) -> str:
    result = subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8"
    )
    return result.stdout.strip()


def fetch_source(source: Source, raw_dir: Path) -> str:
    """Clone the source if it is not present yet and return the checked-out commit SHA."""
    target = raw_dir / source.name
    if not (target / ".git").exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        _git(
            "clone", "--quiet", "--depth", "1", "--filter=blob:none", "--sparse",
            source.repo, str(target),
        )  # fmt: skip
        _git("sparse-checkout", "set", *source.sparse_paths, cwd=target)
    return _git("rev-parse", "HEAD", cwd=target)
