"""Reproduce the truncated table boundaries without invoking a model."""

import json
import pymupdf
from corpus import corpus, OUT
from sc_rag.qa.source_scope import _regions, Scope, HEADING

papers = {p["file"].split("_")[1]: p for p in corpus()[1]}
out = {}
for name, n, required in [
    ("ShadowCatcher", "1", "597"),
    ("DriveFuzz", "2", "1125"),
    ("ATLAS", "2", "DSVT"),
    ("FADE", "4", "10.2"),
]:
    with pymupdf.open(papers[name]["path"]) as doc:
        pages = [page.get_text() for page in doc]
    [(page, t)] = _regions(pages, Scope((), section="table", number=n))
    src = pages[page - 1]
    end = src.index(t) + len(t)
    m = HEADING.match(src, end)
    assert m and required in src and required not in t
    out[name] = dict(page=page, table=n, characters=len(t), false_boundary=m[0], missing_value=required)
(OUT / "table-audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
