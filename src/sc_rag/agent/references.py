"""Match body markers and numbered bibliography entries within the same paper."""

from collections import defaultdict
import re

from .recovery import window

_BRACKETS = re.compile(r"[\[【]\s*(\d{1,4}(?:\s*[,;，、–-]\s*\d{1,4})*)\s*[\]】]")
_TERMS = re.compile(r"[a-zA-Z][a-zA-Z0-9._+-]{1,}")
_STOP = {
    "pdf",
    "the",
    "and",
    "what",
    "which",
    "are",
    "how",
    "who",
    "for",
    "with",
    "cite",
    "paper",
    "reference",
    "references",
    "from",
    "author",
    "year",
    "page",
    "pages",
}


def _numbers(text):
    for match in _BRACKETS.finditer(text):
        for number in re.findall(r"\d+", match[1]):
            yield int(number), match.start()


def _terms(text):
    return {term.lower().strip(".") for term in _TERMS.findall(text)} - _STOP


def _links(question, paper, bodies, entries, selected):
    """Join actual body markers to same-paper bibliography entries in either direction."""
    refs = defaultdict(list)
    for ref in entries:
        if ref.reference_number is not None:
            refs[ref.reference_number].append(ref)
    keywords = _terms(question) - _terms(paper["alias"].replace("_", " "))
    explicit = {number for number, _ in _numbers(question)}
    links = []
    for body in bodies:
        lower = body.text.lower()
        for number, pos in _numbers(body.text):
            if number not in refs or (explicit and number not in explicit):
                continue
            vicinity = lower[max(0, pos - 110) : pos + 45]
            near = lower[max(0, pos - 44) : pos]
            title = " ".join(entry.text.lower() for entry in refs[number])
            score = sum(
                8 * (term in near) + 3 * (term in vicinity) + 4 * (term in title) for term in keywords
            )
            score += 2 * (getattr(body, "parent_id", None) in selected)
            score += 3 * any(entry.parent_id in selected for entry in refs[number])
            if score or explicit or len(bodies) == 1:
                links.append((score, number, pos, body, refs[number]))
    links.sort(key=lambda link: -link[0])
    used = set()
    for _, number, pos, body, refs in links:
        if number in used:
            continue
        used.add(number)
        yield body, pos, refs


def reference_windows(question, paper, parents, selected, restricted_bodies):
    entries = [parent for parent in parents if parent.chunk_type == "reference"]
    bodies = restricted_bodies
    if bodies is None:
        bodies = [parent for parent in parents if parent.chunk_type != "reference"]

    results = []
    numbers = []
    for body, position, refs in _links(question, paper, bodies, entries, selected):
        if restricted_bodies is None:
            results.append(window(body, position, 1350))
        results.extend(window(entry, size=1600) for entry in refs)
        numbers.append(refs[0].reference_number)
        if len(numbers) >= 4:
            break
    return results, numbers


def missing_pairs(paper_ids, spans) -> set[str]:
    """Check supplied evidence or cited spans using the same per-paper rule."""
    body = defaultdict(set)
    refs = defaultdict(set)
    for span in spans:
        paper_id = span.hit.paper_id
        if span.hit.chunk_type == "reference":
            refs[paper_id].add(span.hit.reference_number)
        else:
            body[paper_id].update(number for number, _ in _numbers(span.text))
    return {paper_id for paper_id in paper_ids if not body[paper_id] & refs[paper_id]}
