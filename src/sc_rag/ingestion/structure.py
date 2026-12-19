"""Source-aligned Python adaptation of Tencent WeKnora's heuristic tier.

See licenses/WeKnora-MIT.txt. Keep PDF structural regions disjoint even when
a requested overlap would cross a table, bibliography entry or section.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import replace
import re

from .bibliography import Region, bibliography_regions
from .table_regions import table_regions

# Fenced blocks and display math can span physical PDF pages. Match delimiters
# literally; never replace content by a placeholder that would shift offsets.
_FENCE = re.compile(r"^[ \t]*(\x60{3,}|~{3,})[^\n]*\n.*?^[ \t]*\1[ \t]*$", re.M | re.S)
_MATH = re.compile(
    r"\$\$.*?\$\$|\\\[.*?\\\]|\\begin\{(equation\*?|align\*?|displaymath)\}.*?\\end\{\1\}", re.S
)
_PIPE = re.compile(r"(?m)^[ \t]*\|[^\n]*\|[ \t]*$(?:\n[ \t]*\|[^\n]*\|[ \t]*$)+")
_FIGURE = re.compile(
    r"(?im)^[ \t]*(?:fig(?:ure)?\.?|图)[ \t]*(\d+(?:\.\d+)*)(?:[.:：][ \t]*|[ \t]+)(?!(?:and|shows?|illustrates?|is|in)\b)[^\n]+"
)
_MARKDOWN = re.compile(r"(#{1,6})[ \t]+(.+)")
_CHAPTER = re.compile(
    r"(?i)(?:chapter|section|part|kapitel|abschnitt|teil)\s+(?:\d+|[IVX]+)(?:[.: ].*)?|第\s*[零〇一二三四五六七八九十百千万\d]+\s*(章|节|節|部分|篇).*"
)
_NUMBERED = re.compile(r"(\d{1,2}(?:\.\d{1,2}){0,3}|[IVX]{1,5})(\.?)[ \t]+(.+)")
_CAPS = re.compile(r"[A-ZÄÖÜ][A-ZÄÖÜ \-]{3,80}:?")
_STANDALONE = re.compile(
    r"(?i)abstract|摘要|introduction|conclusion[s]?|discussion|results|methods?|experiments?|related work|引言|结论|实验结果|appendix(?: [A-Z])?|附录(?:[A-Z一二三])?"
)
_SPLIT_NUM = re.compile(r"(?:\d{1,2}(?:\.\d{1,2}){0,3}|[IVX]{1,5})\.?")
_SEP = re.compile(
    r"(?im)^(?:[ \t]*(?:-{3,}|={3,}|\*{3,}|_{3,})[ \t]*|(?:Seite|Page|页码?)\s+\d+(?:\s*(?:von|of|/)\s*\d+)?[ \t]*)$|\f|\n{3,}"
)
_LINE = re.compile(r"^[^\n]+", re.M)


def _heading(line):
    if re.match(r"^(?:Abstract|ABSTRACT|摘要)(?:[.:：—–-]|[ \t]+[A-Z])", line):
        return 1, "摘要" if line.startswith("摘要") else "Abstract"
    if not line or len(line) > 155:
        return None
    md = _MARKDOWN.fullmatch(line)
    if md:
        return len(md[1]), md[2].rstrip("# ").strip()
    chapter = _CHAPTER.fullmatch(line)
    if chapter:
        return (2 if chapter[1] in ("节", "節") else 1), line
    match = _NUMBERED.fullmatch(line)
    if match:
        num, dot, title = match.groups()
        if (
            not title.endswith((".", ",", ";"))
            and not title[0].isdigit()
            and (title[0].isupper() or "\u3400" <= title[0] <= "\u9fff" or dot)
            and len(title.split()) <= 14
        ):
            return num.count(".") + 1, line
    if _STANDALONE.fullmatch(line) or _CAPS.fullmatch(line):
        return 1, line
    return None


def _sections(text, start, end, path):
    """Track numbered, ATX and plain headings. Keep split number/title lines together."""
    cursor = start
    lines = list(_LINE.finditer(text, start, end))
    skip = -1
    for i, line in enumerate(lines):
        if i == skip:
            continue
        title = line[0].strip()
        if _SPLIT_NUM.fullmatch(title) and i + 1 < len(lines):
            following = lines[i + 1][0].strip()
            if _CAPS.fullmatch(following) or _STANDALONE.fullmatch(following):
                title += " " + following
                skip = i + 1
        heading = _heading(title)
        # Consecutive uppercase labels in a plot or a map are weak boundaries.
        if _CAPS.fullmatch(title) and not _STANDALONE.fullmatch(title):
            if len(title) < 6 or (i + 1 < len(lines) and _CAPS.fullmatch(lines[i + 1][0].strip())):
                continue
        if not heading:
            continue
        if cursor < line.start():
            yield _section(cursor, line.start(), path)
        depth, name = heading
        del path[depth - 1 :]
        path.append(name)
        cursor = line.start()
    if cursor < end:
        yield _section(cursor, end, path)


def _section(start, end, path):
    label = path[-1] if path else ""
    kind = "section" if path else "body"
    if re.search(r"(?i)(?:^|\s)(?:abstract|摘要)$", label):
        kind = "abstract"
    elif path and re.search(r"(?i)^(?:appendix|附录)", path[0]):
        kind = "appendix"
    elif any(re.search(r"(?i)\b(?:experiments?|experimental (?:setup|results))\b|实验", p) for p in path):
        kind = "experiment"
    return Region(start, end, kind, path=tuple(path))


def regions(text, page_map):
    """Construct non-overlapping, lossless intervals in the normalized document."""
    protected = [
        Region(m.start(), m.end(), kind)
        for pattern, kind in ((_FENCE, "code"), (_MATH, "equation"))
        for m in pattern.finditer(text)
    ]
    spans = [(r.start, r.end) for r in protected]
    literal_spans = tuple(spans)
    for page in page_map:
        for table in table_regions(text[page.start : page.end]):
            table = replace(table, start=table.start + page.start, end=table.end + page.start)
            if not any(a <= table.start < b for a, b in literal_spans):
                protected.append(table)
                spans.append((table.start, table.end))
    protected.extend(
        Region(m.start(), m.end(), "table", caption=m[0].splitlines()[0][:400]) for m in _PIPE.finditer(text)
    )
    for page in page_map:
        for match in _FIGURE.finditer(text, page.start, page.end):
            end = match.end()
            # Wrapped PDF captions. Stop at a sentence, heading or new float.
            for line in _LINE.finditer(text, end, min(end + 500, page.end)):
                if (
                    line.start() != end + 1
                    or text[end - 1] in ".。!?"
                    or _heading(line[0].strip())
                    or re.match(r"(?i)(?:fig(?:ure)?\.?|table|图|表)\s*\d", line[0])
                ):
                    break
                end = line.end()
            protected.append(
                Region(
                    match.start(),
                    end,
                    "figure_caption",
                    match[1],
                    text[match.start() : end].strip()[:400],
                )
            )
    # Reserve bibliography ranges before recognizing ordinary headings or tables.
    specials = [r for r in bibliography_regions(text, spans) if r.kind == "reference"]
    protected.sort(key=lambda r: (r.start, -r.end))
    i = 0
    path = []
    cursor = 0
    for ref in [*specials, Region(len(text), len(text))]:
        while i < len(protected) and protected[i].start < ref.start:
            block = protected[i]
            i += 1
            if block.start < cursor:
                continue
            yield from _sections(text, cursor, block.start, path)
            cursor = min(block.end, ref.start)
            yield replace(block, end=cursor, path=tuple(path))
        yield from _sections(text, cursor, ref.start, path)
        if ref.start < ref.end:
            yield replace(ref, path=("References",))
            path.clear()
        cursor = ref.end


def _pack(text, size, overlap, bounds, rows):
    """Greedy packing with a hard cap and overlap aligned to nearby boundaries."""
    start = 0
    last = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            lo = max(last + 1, start + max(1, size // 4))
            pos = bisect_right(bounds, end) - 1
            if pos >= 0 and bounds[pos] >= lo:
                end = bounds[pos]
            else:
                for markers in (("\n",), (". ", "。", "！", "？", "! ", "? ", "; ", "；"), (" ",)):
                    cut = max(text.rfind(mark, lo if not rows else last, end) for mark in markers)
                    if cut >= 0:
                        end = cut + 1
                        break
        yield start, end
        if end == len(text):
            return
        target = max(start + 1, end - overlap)
        if overlap:
            lower = max(start + 1, end - 2 * overlap)
            prev = bisect_left(bounds, end) - 1
            if prev >= 0 and bounds[prev] >= lower:
                target = bounds[prev]
            else:
                newline = text.rfind("\n", lower, target)
                if newline >= 0:
                    target = newline + 1
            if rows and text[target - 1] != "\n":
                target = end
        # Avoid repeatedly consuming the same narrow boundary.
        start = max(target, end - (size - 1))
        last = end


def _valid(text, offsets, size, *, check_size_distribution=True):
    end = 0
    tiny = 0
    for a, b in offsets:
        if not 0 <= a < b <= len(text) or b - a > size or text[end:a].strip() or b <= end:
            return False
        tiny += b - a < min(50, size // 4)
        end = b
    return not text[end:].strip() and (not check_size_distribution or tiny <= max(2, len(offsets) // 4))


def split(text, size, overlap, page_map, kind, fallback):
    """Run heuristic packing at both levels. Fall back locally on unusable output."""
    rows = kind in ("table", "code", "equation")
    bounds = set()
    if not rows:
        bounds.update(p.start for p in page_map if p.start)
        bounds.update(m.end() for m in _SEP.finditer(text))
        bounds.update(m.end() for m in re.finditer(r"\n\n+", text))
    offsets = []
    for a, b in _pack(text, size, overlap, sorted(bounds), rows):
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            offsets.append((a, b))
    if not _valid(text, offsets, size):
        offsets = fallback(text, size, overlap)
        if not _valid(text, offsets, size, check_size_distribution=False):
            raise ValueError("Chunking failed to cover the complete source region")
        return offsets, "length"
    return offsets, "heuristic"
