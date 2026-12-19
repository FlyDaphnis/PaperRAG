"""Resolve named sources and restrict evidence before planning and generation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
import unicodedata

from ..models import SearchHit
from ..ingestion.table_regions import number as _number, table_regions


@dataclass(frozen=True)
class Scope:
    papers: tuple[dict, ...]
    pages: tuple[int, ...] = ()
    section: str = ""
    number: str = ""
    error: str = ""
    parts: tuple[Scope, ...] = ()

    @property
    def aliases(self):
        return [paper["alias"] for paper in self.papers]

    @property
    def ids(self):
        return [paper["paper_id"] for paper in self.papers]

    @property
    def restricted(self):
        return bool(self.pages or self.section or self.error or self.parts)


PAGE = re.compile(
    r"(?:第\s*|PDF\s*)?(\d{1,5})(?:\s*(?:[-–—~至到])\s*(\d{1,5}))?\s*页(?!码)"
    r"|\b(?:pp?\.|pages?)\s*(\d{1,5})(?:\s*[-–]\s*(\d{1,5}))?",
    re.I,
)
NUM = r"(?:\d+(?:\.\d+)*|[IVXLCDM]+)"
SECTION = re.compile(rf"(?:第\s*({NUM})\s*[章节]|(?:\bsection\s+|§\s*)({NUM})(?![a-z0-9]))", re.I)
TABLE = re.compile(rf"(?:表格?|\btable)\s*({NUM})(?![a-z0-9])", re.I)
NAMED = {
    "abstract": r"摘要|\babstract\b",
    "introduction": r"引言|绪论|\bintroduction\b",
    "conclusion": r"结论(?:部分|章节|一节)|\bconclusions?\s+section\b",
    "methods": r"方法(?:部分|章节|一节)|\bmethods?\s+section\b",
    "results": r"实验结果(?:部分|章节|一节)|\bresults?\s+section\b",
}
MULTI = re.compile(r"对比|比较|对照|两篇|各自|异同|前者|后者|分别|\bcompare\b", re.I)
BIB = re.compile(
    r"参考文献|书目|文末|文献条目|bibliography|reference (?:entry|list)|\breferences\b",
    re.I,
)
BODY = re.compile(
    r"正文|文中|标号|引[了用]|引文|文献编号|引用号|两处|两部分|in.text|cited|citation",
    re.I,
)


def needs_pair(question):
    # A request restricted exclusively to a page or section never authorizes a wider read.
    return bool(
        BIB.search(question)
        and BODY.search(question)
        and not re.search(r"(?:只|仅)(?:根据|限|看|读|按|用)|\bonly\b", question, re.I)
    )


GLOBAL = re.compile(
    r"全库|多少篇|几篇|哪些(?:论文|文章|文献)|所有(?:论文|文献)|全部(?:论文|文献)|\b(?:which|how many) papers\b",
    re.I,
)


def _normalize(value):
    return unicodedata.normalize("NFKC", value).casefold().translate(str.maketrans("‐‑–—", "----"))


def _names(paper):
    for name in {paper["alias"], paper["title"]}:
        name = _normalize(name)
        yield name
        # Managed filenames commonly contain a year, short name and description.
        tokens = re.split(r"[_｜]", name)
        for token in tokens:
            if len(token) >= 4 and not token.isdigit():
                yield token
    # An English title can differ from the managed filename. Match a leading
    # multiword prefix, never a loose bag of words from the document body.
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", _normalize(paper["header"]).split(":", 1)[0])
    for size in range(4, min(16, len(words)) + 1):
        yield " ".join(words[:size])


def _targets(question, headers, constrained):
    found = []
    for paper in headers.values():
        for name in set(_names(paper)):
            if not name or name not in question:
                continue
            match = re.search(r"(?<![a-z0-9])" + re.escape(name) + r"(?![a-z0-9])", question)
            if not match:
                continue
            start, end = match.span()
            explicit = bool(
                re.match(
                    r"\s*(?:[》\]]|的?\s*(?:原?论文|一文|文章|文中|中|里))",
                    question[end:],
                )
            )
            if constrained or explicit or MULTI.search(question) or len(name.split()) >= 4:
                found.append((start, -len(name), paper["paper_id"]))
    result = []
    end = 0
    for start, negative_length, pid in sorted(found):
        if start < end:
            continue
        if sum(1 for a, b, _ in found if (a, b) == (start, negative_length)) > 1:
            return ()
        if pid not in result:
            result.append(pid)
        end = start - negative_length
    return tuple(headers[pid] for pid in result)


def resolve_scope(question, tools, *, headers=None, split=True):
    if not hasattr(tools, "source_headers"):
        return None
    q = " ".join(_normalize(question).split())
    pages = []
    for m in PAGE.finditer(q):
        start = int(m[1] or m[3])
        end = int(m[2] or m[4] or start)
        if start < 1 or not start <= end < start + 10:
            return Scope((), error="invalid_page_range")
        pages.extend(range(start, end + 1))
    table = TABLE.search(q)
    section = SECTION.search(q)
    named = next(
        ((name, m) for name, pattern in NAMED.items() if (m := re.search(pattern, q))),
        None,
    )
    number = ""
    if table:
        kind, number = "table", table[1]
    elif section:
        kind, number = "section", section[1] or section[2]
    else:
        kind = named[0] if named else ""
    restricted = bool(kind or pages)
    if GLOBAL.search(q) and not restricted:
        return None
    # A term mentioned later in the question is often a model, not a second paper.
    prefix = q
    if restricted:
        anchor = table or section or (named and named[1]) or PAGE.search(q)
        prefix = q[: anchor.start()]
    headers = tools.source_headers() if headers is None else headers
    if (
        split
        and restricted
        and len(list(PAGE.finditer(q)))
        + len(list(TABLE.finditer(q)))
        + len(list(SECTION.finditer(q)))
        + sum(bool(re.search(pattern, q)) for pattern in NAMED.values())
        >= 2
    ):
        # Bind "A table 1 and B table 2" separately. Never form a cross product.
        parts = []
        for clause in re.split(r"[,，;；、]|以及|和|与|及|\band\b|\bvs\.?\s", q):
            if not (
                PAGE.search(clause)
                or TABLE.search(clause)
                or SECTION.search(clause)
                or any(re.search(x, clause) for x in NAMED.values())
            ):
                continue
            part = resolve_scope(clause, tools, headers=headers, split=False)
            if part and part.restricted:
                parts.append(part)
        if len(parts) > 1 and any(p.error for p in parts) and MULTI.search(q):
            return Scope((), error="unresolved_source")
        if len(parts) > 1 and sum(bool(p.papers) for p in parts) >= 2:
            if any(p.error or len(p.papers) != 1 for p in parts) or len(parts) > 4:
                return Scope((), error="ambiguous_source")
            sources = tuple({p.ids[0]: p.papers[0] for p in parts}.values())
            return Scope(sources, parts=tuple(parts))
    # A paper named before the citation question is the host. Later model or
    # dataset names in the question may themselves coincide with other papers.
    if needs_pair(q):
        lead = re.split(r"正文|相关工作|在|实验|评测|[,，。;；]|的|介绍|\bcites?\b", prefix)
        for phrase in lead:
            hosts = _targets(phrase, headers, True)
            if hosts:
                if len(hosts) == 1 and not re.search(
                    r"对比|对照|比较|\bcompare\b",
                    prefix[: prefix.find(phrase) + len(phrase)],
                ):
                    return Scope(hosts, tuple(dict.fromkeys(pages)), kind, number)
                break
    papers = _targets(prefix, headers, restricted or needs_pair(q))
    if not papers and restricted:
        papers = _targets(q, headers, True)
    if not papers:
        return Scope((), error="unresolved_source") if restricted else None
    if len(papers) > 4 or ("两篇" in q and len(papers) != 2):
        return Scope((), error="ambiguous_source")
    return Scope(papers, tuple(dict.fromkeys(pages)), kind, number)


ABSTRACT = re.compile(r"(?im)^[ \t]*(?:abstract\b|摘\s*要)[ \t:：.\-–—]*")
ABSTRACT_END = re.compile(
    r"(?im)^[ \t]*(?:key\s*words?\b|index terms\b|ccs concepts\b|permission to make\b|"
    r"acm reference format|关\s*键\s*词|(?:1|I)\.?\s*(?:introduction\b|引言|绪论)|"
    r"introduction\s*$|引言\s*$|绪论\s*$|1\s+\|)"
)
HEADING = re.compile(
    rf"(?m)^[ \t]*(?:(?P<num>{NUM})[.)]?[ \t|]+|(?P<split>{NUM})[.]?\n|"
    rf"第(?P<zh>{NUM})[章节]\s*)(?P<title>[A-Z\u4e00-\u9fff][^\n]{{0,85}})$"
)
HEADINGS = {
    "introduction": r"introduction|引言|绪论",
    "methods": r"(?:materials and )?methods?|methodology|方法|研究方法",
    "results": r"(?:experimental )?results?|实验结果|结果",
    "conclusion": r"conclusions?(?: and future work)?|结论(?:与展望)?",
}


def _regions(pages, scope):
    """Return contiguous raw PDF text intervals with original 1-based page numbers."""
    if not scope.section:
        return [(n, pages[n - 1]) for n in scope.pages if n <= len(pages)]
    if scope.section == "table":
        selected = []
        for n, page in enumerate(pages, 1):
            if scope.pages and n not in scope.pages:
                continue
            for region in table_regions(page):
                if region.number == _number(scope.number):
                    selected.append((n, page[region.start : region.end]))
        return selected
    text = "\n".join(pages)
    start = end = None
    if scope.section == "abstract":
        marker = ABSTRACT.search(text, 0, len("\n".join(pages[:3])))
        if not marker:
            return []
        start = marker.end()
        stop = ABSTRACT_END.search(text, start)
        if stop and stop.start() - start <= 6500:
            end = stop.start()
        else:
            # No reliable end marker. Do not pass the remainder of the paper as an abstract.
            return []
    else:
        headings = []
        title_starts = set()
        for m in HEADING.finditer(text):
            title_starts.add(m.start("title"))
            headings.append((m.start(), (m["num"] or m["split"] or m["zh"]).casefold(), m["title"]))
        for m in re.finditer(
            r"(?im)^[ \t]*(?:" + "|".join(HEADINGS.values()) + r"|references|参考文献)[ \t]*$",
            text,
        ):
            if m.start() not in title_starts:
                headings.append((m.start(), "", m[0].strip()))
        for position, num, title in sorted(headings):
            if start is not None:
                if position > start and not (num and num.startswith(root + ".")):
                    end = position
                    break
            elif (
                _number(num) == _number(scope.number)
                if scope.section == "section"
                else re.fullmatch(HEADINGS[scope.section], title.strip(), re.I)
            ):
                start, root = position, num
        if start is None:
            return []
        end = end or len(text)
    result = []
    pos = 0
    for n, page in enumerate(pages, 1):
        if start < pos + len(page) and end > pos and (not scope.pages or n in scope.pages):
            raw = page[max(0, start - pos) : end - pos]
            if raw.strip():
                result.append((n, raw))
        pos += len(page) + 1
    return result


def scoped_hits(scope, tools):
    if scope.error:
        return []
    pages_by_id = tools.source_pages(scope.ids)
    if scope.parts:
        combined = {}
        for part in scope.parts:
            hits = _scoped_hits(part, pages_by_id)
            if not hits:
                return []
            combined.update((hit.chunk_id, hit) for hit in hits)
        return list(combined.values())
    return _scoped_hits(scope, pages_by_id)


def _scoped_hits(scope, pages_by_id):
    hits = []
    for p in scope.papers:
        pid = p["paper_id"]
        pages = pages_by_id.get(pid, [])
        if scope.pages and max(scope.pages) > len(pages):
            return []
        regions = _regions(pages, scope)
        if not regions:
            return []
        for page, text in regions:
            if not text.strip():
                return []
            digest = hashlib.sha256(text.encode()).hexdigest()[:16]
            hits.append(
                SearchHit(
                    paper_id=pid,
                    alias=p["alias"],
                    title=p["title"],
                    text=text,
                    chunk_type=scope.section or "page",
                    table_number=(_number(scope.number) if scope.section == "table" else None),
                    page_start=page,
                    page_end=page,
                    page=page,
                    rank=len(hits) + 1,
                    score=1,
                    chunk_id=f"{pid}:pdf:{page}:{digest}",
                )
            )
    return hits
