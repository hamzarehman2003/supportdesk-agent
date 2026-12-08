from __future__ import annotations

from pathlib import Path

from supportdesk.ingestion.parse import MAX_CHARS, chunk_page, clean_markdown, page_url, slugify
from supportdesk.ingestion.sources import SOURCES

FASTAPI = next(s for s in SOURCES if s.name == "fastapi")

PAGE = """# First Steps { #first-steps }

The simplest FastAPI file could look like this:

{* ../../docs_src/first_steps/tutorial001.py hl[1] *}

/// tip | Good to know

You can use the [official extension](https://example.com/ext) too.

///

<div class="termy">

```console
$ <font color="#4E9A06">fastapi</font> dev main.py
```

</div>

## Check it { #check-it }

Open your browser at `http://127.0.0.1:8000`. You will see the JSON response, and this
sentence is here only to make the section long enough to stand as its own chunk in the test.
It keeps going for a little while so that it clears the minimum chunk size comfortably.

::: fastapi.FastAPI
    options:
        members:
            - get
            - post
"""


def make_repo(tmp_path: Path) -> Path:
    src = tmp_path / "docs_src" / "first_steps"
    src.mkdir(parents=True)
    (src / "tutorial001.py").write_text(
        "from fastapi import FastAPI\n\napp = FastAPI()\n", encoding="utf-8"
    )
    return tmp_path


def test_clean_markdown_inlines_code_and_strips_markup(tmp_path):
    text = "\n".join(clean_markdown(PAGE, make_repo(tmp_path)))
    assert "app = FastAPI()" in text  # the include directive became real code
    assert "{*" not in text
    assert "Tip (Good to know):" in text and "///" not in text
    assert "official extension" in text and "example.com" not in text
    assert "<font" not in text and "<div" not in text
    assert "$ fastapi dev main.py" in text
    assert "API reference for `fastapi.FastAPI`. Members: get, post." in text


def test_repeated_include_is_only_expanded_once(tmp_path):
    include = "{* ../../docs_src/first_steps/tutorial001.py hl[1] *}"
    page = f"# T\n\n{include}\n\nSome text.\n\n{include}\n"
    text = "\n".join(clean_markdown(page, make_repo(tmp_path)))
    assert text.count("app = FastAPI()") == 1


def test_chunks_carry_title_section_and_deep_link(tmp_path):
    chunks = chunk_page(FASTAPI, "tutorial/first-steps.md", PAGE, make_repo(tmp_path))
    assert chunks[0].page_title == "First Steps"
    assert chunks[0].page_path == "fastapi/tutorial/first-steps.md"
    assert chunks[0].url == "https://fastapi.tiangolo.com/tutorial/first-steps/"
    check = next(c for c in chunks if c.section == "Check it")
    assert check.url.endswith("/tutorial/first-steps/#check-it")
    assert check.embed_text.startswith("FastAPI documentation: First Steps > Check it")
    assert len({c.id for c in chunks}) == len(chunks)


def test_long_pages_are_split_without_breaking_code_fences(tmp_path):
    code = "\n".join(f"line_{i} = {i}" for i in range(40))
    prose = f"Paragraph of explanation that is reasonably long. {'word ' * 60}"
    section = f"{prose}\n\n```python\n{code}\n```\n"
    page = "# Big\n\n" + "\n".join(f"## Part {i}\n\n{section}" for i in range(6))
    chunks = chunk_page(FASTAPI, "big.md", page, tmp_path)
    assert len(chunks) >= 6
    for chunk in chunks:
        assert len(chunk.text) <= MAX_CHARS * 1.2
        assert chunk.text.count("```") % 2 == 0  # every opened fence is closed


def test_stub_pages_are_skipped(tmp_path):
    assert chunk_page(FASTAPI, "stub.md", "# Stub\n\nToo short.\n", tmp_path) == []


def test_page_url_and_slug():
    assert page_url(FASTAPI, "index.md") == "https://fastapi.tiangolo.com/"
    assert page_url(FASTAPI, "tutorial/index.md") == "https://fastapi.tiangolo.com/tutorial/"
    assert page_url(FASTAPI, "async.md", "in-a-hurry") == (
        "https://fastapi.tiangolo.com/async/#in-a-hurry"
    )
    assert slugify("Path Parameters and `Query`!") == "path-parameters-and-query"
