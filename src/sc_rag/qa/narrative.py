"""Draft decoding and structural citation contracts, not semantic fact verification."""

import json
import re


def is_single_definition(question):
    text = question.strip().rstrip("？?。.!！").strip()
    if re.search(r"[,，;；\n]|以及|并且|优缺点|区别|比较|\band\b", text, re.I):
        return False
    return bool(
        re.fullmatch(r"(?:请问|请解释)?什么是.{1,40}|.{1,40}是什么|(?:what is|define)\s+.{1,80}", text, re.I)
    )


def render_references(answer, citation_map):
    """Deduplicate adjacent display references, retaining all audited spans."""

    def replace_group(match):
        identifiers = re.findall(r"\[(E\d+\.S\d+)\]", match[0])
        labels = dict.fromkeys(
            f"[{citation_map[identifier].alias}, PDF p.{citation_map[identifier].page}]"
            for identifier in identifiers
        )
        return " ".join(labels)

    return re.sub(r"\[E\d+\.S\d+\](?:[ \t]*\[E\d+\.S\d+\])*", replace_group, answer)


class AnswerDeltaDecoder:
    """Decode only the first top-level answer string; never forward JSON syntax."""

    def __init__(self, on_delta):
        self.on_delta = on_delta
        self.buffer = ""
        self.emitted = 0

    def feed(self, delta):
        self.buffer += delta
        match = re.match(r'^\s*\{\s*"answer"\s*:\s*"', self.buffer)
        if not match:
            return
        value = self.buffer[match.end() :]
        # Find the closing quote, respecting escapes; decode only complete units.
        i = 0
        while i < len(value):
            if value[i] == '"':
                break
            if value[i] == "\\":
                width = 6 if value[i : i + 2] == "\\u" else 2
                if i + width > len(value):
                    break
                i += width
            else:
                i += 1
        try:
            decoded = json.loads('"' + value[:i] + '"')
        except (ValueError, UnicodeError):
            return
        # Hold a trailing high surrogate until its low surrogate arrives.
        if decoded and 0xD800 <= ord(decoded[-1]) <= 0xDBFF:
            decoded = decoded[:-1]
        if len(decoded) > self.emitted:
            self.on_delta(decoded[self.emitted :])
            self.emitted = len(decoded)


def narrative_issue(answer, claims):
    """Require cited substantive blocks linked to audited claims, not entailment."""
    if not answer or not answer.strip():
        return "empty_narrative"
    allowed = {c.span_id for claim in claims for c in claim.citations}
    refs = re.findall(r"\[(E[^\]\n]*)\]", answer)
    if any(ref not in allowed for ref in refs):
        return "narrative_unknown_or_unaudited_citation"
    substantive = 0
    for block in re.split(r"\n\s*\n", answer.strip()):
        for line in block.splitlines():
            if not line.strip():
                continue
            # Only short topic headings and explicit neutral transitions are exempt.
            if re.fullmatch(r"#{1,6}\s+[^。！？.!?\[\]]{1,60}", line.strip()):
                continue
            if line.strip() in ("综上：", "下面分项说明：", "Summary:", "Details:"):
                continue
            substantive += 1
            if not re.search(r"\[E\d+\.S\d+\]", line):
                return "narrative_uncited_substantive_block"
    return None if substantive else "empty_narrative"


def reference_question(question, history):
    """Use prior user wording only when the current question contains references."""
    if re.search(
        r"这个|那个|它|上述|前面|刚才|这些|它们|\b(it|this|that|these|those|they)\b", question, re.I
    ):
        previous = next((m["content"] for m in reversed(history) if m.get("role") == "user"), "")
        if previous:
            return question + "\nReference context (not evidence): " + previous[-1500:]
    return question
