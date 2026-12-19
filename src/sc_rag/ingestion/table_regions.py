"""Page-local table boundaries shared by PDF lookup and document indexing."""

import re

from .bibliography import Region, REFERENCES

CAPTION = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*)?(?:table|表)[ \t]*(\d+(?:\.\d+)*|[IVXLCDM]+)"
    r"(?=[.:：\s]|$)(?![ \t]+(?:shows?|lists?|presents?|reports?|summari[sz]es?|provides?|compares?|"
    r"illustrates?|gives?|displays?|contains?|describes?|is|and|in|we|for|of)\b)[^\n]*",
    re.I | re.M,
)
# Never treat an arbitrary numeric cell followed by a capitalized cell as a section.
_BOUNDARY = re.compile(
    r"^(?:#{1,6}\s+|(?:Figure|Fig\.?|图)\s*\d+[:.：\s]|"
    r"(?:\d{1,2}|[IVX]+)\.\s+[A-Z][a-zA-Z ]{2,}$|"
    r"\d{1,2}(?:\.\d{1,2}){1,3}\.?\s+(?:Results|Discussion|Experiments|Methods|Conclusion)\b|"
    r"(?:\d{1,2}|[IVX]+)\s+(?:Results|Methods|Discussion|Conclusion|Experiments|Implementation)\b|"
    r"(?:Appendix|APPENDIX)\b)"
)
_NUMBER = re.compile(r"(?:\d{1,2}(?:\.\d{1,2}){0,3}|[IVX]+)\.?")
_PROSE = re.compile(r"[a-zA-Z]{2,}")
_VALUE = re.compile(r"^[<>=+~±−\-]?\d+(?:[./+−\-]\d+)*%?$")


def number(value):
    if not re.fullmatch("[ivxlcdm]+", value, re.I):
        return value
    values = dict(i=1, v=5, x=10, l=50, c=100, d=500, m=1000)
    digits = [values[c] for c in value.lower()]
    return str(sum(-n if i + 1 < len(digits) and digits[i + 1] > n else n for i, n in enumerate(digits)))


def _axis_ticks(lines):
    ticks = [m[0].strip() for m in lines]
    if not all(re.fullmatch(r"-?\d{1,4}", s) for s in ticks):
        return False
    steps = {int(b) - int(a) for a, b in zip(ticks, ticks[1:])}
    return len(steps) == 1 and 0 not in steps


def _table_end(text, start, stop):
    lines = list(_LINE.finditer(text, start, stop))
    values = 0
    for i, match in enumerate(lines):
        s = match[0].strip()
        if s.startswith("|") and s.endswith("|"):
            values += 1
            continue
        if REFERENCES.fullmatch(s):
            # A References column often occurs before the first value in a grid.
            if values or (i + 1 < len(lines) and re.match(r"\[\d+\][ \t]+", lines[i + 1][0])):
                return match.start()
            continue
        if _BOUNDARY.match(s) or (values and re.fullmatch(r"[A-Z][a-z]+ [a-z -]{8,}\([A-Z]\)\.", s)):
            return match.start()
        # A plot's axis ticks before the following figure caption are not table rows.
        if (
            values
            and i + 4 < len(lines)
            and _axis_ticks(lines[i : i + 5])
            and re.search(
                r"(?m)^(?:Fig\.|Figure|图)\s*\d",
                text[match.start() : min(stop, match.start() + 500)],
            )
        ):
            return match.start()
        if _NUMBER.fullmatch(s) and i + 1 < len(lines):
            title = lines[i + 1][0].strip()
            if re.fullmatch(r"[A-Z][A-Z \-]{3,72}", title) and (
                (i + 2 < len(lines) and len(_PROSE.findall(lines[i + 2][0])) >= 8 and len(title.split()) >= 2)
                or re.fullmatch(r"INTRODUCTION|RESULTS|METHODS|CONCLUSION|DISCUSSION|IMPLEMENTATION", title)
            ):
                return match.start()
            if s.count(".") >= 2 and re.match(r"[A-Z].{2,50}\. [A-Z]", title):
                return match.start()
        if _VALUE.fullmatch(s) or "|" in s or re.search(r"\s\d+(?:\.\d+)?%?$", s):
            values += 1
        elif values and (len(_PROSE.findall(s)) >= 9 or len(re.findall(r"[\u4e00-\u9fff]", s)) >= 28):
            return match.start()
    return stop


_LINE = re.compile(r"^[^\n]+", re.M)


def table_regions(page):
    """Keep exact page offsets. Detect dense value grids preceding a bottom caption."""
    caps = list(CAPTION.finditer(page))
    cursor = 0
    for i, cap in enumerate(caps):
        stop = caps[i + 1].start() if i + 1 < len(caps) else len(page)
        start = cap.start()
        before = page[cursor:start].strip().splitlines()
        if (
            len(before) >= 6
            and sum(bool(_VALUE.fullmatch(t.strip())) for t in before) >= len(before) * 0.4
            and not any(len(_PROSE.findall(t)) >= 9 for t in before)
        ):
            start = cursor
            end = cap.end()
            if not cap[0].rstrip().endswith((".", "。")):
                nxt = _LINE.search(page, cap.end(), stop)
                if nxt and nxt[0].rstrip().endswith((".", "。")):
                    end = nxt.end()
        else:
            end = _table_end(page, cap.end(), stop)
        yield Region(start, end, "table", number(cap[1]), cap[0].strip()[:400])
        cursor = end
