"""Bibliography spans in source coordinates, including continuation pages."""

import re
from dataclasses import dataclass
from bisect import bisect_right


@dataclass(frozen=True)
class Region:
    start: int
    end: int
    kind: str = "body"
    number: str | None = None
    caption: str | None = None
    path: tuple[str, ...] = ()


_PREFIX = r"[ \t]*(?:#{1,6}[ \t]+)?(?:(?:\d+(?:\.\d+)*|[IVX]+)\.?[ \t]+)?"
REFERENCES = re.compile(
    rf"^{_PREFIX}(?:references|bibliography|参考文献|引用文献)[ \t]*[:：]?[ \t]*\r?$", re.I | re.M
)
_END = re.compile(
    rf"^{_PREFIX}(?:(?:appendix|appendices|supplementary material|acknowledg(?:e)?ments?|"
    r"author biographies|附录|致谢|作者简介)(?:[ \t:：.].{0,100}|[A-Z一二三四五])?"
    r"|OPEN SCIENCE|FUNDING|(?-i:A(?:\. |\n)[A-Z][a-zA-Z]{1,30} [^,\n]{1,65})"
    r"|(?-i:[A-Z][A-Z ]{3,60} \(.{1,70}IEEE\).{0,65})"
    r"|(?-i:[A-Z][a-z]+ [A-Z][a-z]+ is currently .{0,85})"
    r"|(?-i:[A-Z][a-z]+ [A-Z][a-z]+ received the .{0,85}))[ \t]*\r?$",
    re.I | re.M,
)
_ENTRY = re.compile(
    r"^[ \t]*(?:\[[ \t]*(\d{1,5})[ \t]*\]|【(\d{1,5})】|"
    r"(\d{1,3})[.)](?:[ \t]+|\n)(?=[A-Z\u3400-\u9fff]))",
    re.M,
)


def bibliography_regions(text: str, protected=()):
    """Return a partition. Unknown reference styles stay intact, without invented IDs."""
    # Binary search avoids rescanning all protected ranges for each entry.
    starts = []
    ends = []
    for a, b in sorted(protected):
        starts.append(a)
        ends.append(max(b, ends[-1] if ends else 0))

    def inside(offset):
        i = bisect_right(starts, offset) - 1
        return i >= 0 and offset < ends[i]

    cursor = 0
    headings = [m for m in REFERENCES.finditer(text) if not inside(m.start())]
    for pos, heading in enumerate(headings):
        if heading.start() < cursor:
            continue
        # A table column named "References" or a TOC label may precede
        # the actual bibliography. Only trust an earlier heading with entries.
        first = text[heading.end() : heading.end() + 200].lstrip()
        if pos + 1 < len(headings) and not _ENTRY.match(first):
            continue
        if cursor < heading.start():
            yield Region(cursor, heading.start())
        stop = next((m for m in _END.finditer(text, heading.end()) if not inside(m.start())), None)
        end = stop.start() if stop else len(text)
        start = heading.start()
        number = None
        style = None
        for entry in _ENTRY.finditer(text, heading.end(), end):
            if inside(entry.start()):
                continue
            # Do not count a wrapped page number ("257. Springer, ...")
            # as another entry in a bracketed bibliography.
            current_style = entry.lastindex
            if style is not None and style != current_style:
                continue
            style = current_style
            if number is not None:
                yield Region(start, entry.start(), "reference", number)
                start = entry.start()
            number = next(n for n in entry.groups() if n)
        yield Region(start, end, "reference", number)
        cursor = end
    if cursor < len(text):
        yield Region(cursor, len(text))
