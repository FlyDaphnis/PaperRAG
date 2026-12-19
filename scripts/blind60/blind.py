"""Build one-way blinded packets with no answer-key access. Keep system keys apart."""

from pathlib import Path
import json, hashlib, random, re, html
from corpus import DATA, OUT


def dump(dest, obj):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    tmp.replace(dest)


def load(path):
    return json.loads(path.read_text())


def normalize(r):
    refs = {
        x.get("id"): x.get("knowledge_filename") or x.get("knowledge_title") for x in r.get("refs", [])
    }

    def kb(tag):
        attrs = dict(re.findall(r'(\w+)="([^"]+)"', tag[0]))
        title = attrs.get("doc") or refs.get(attrs.get("chunk_id")) or "文档"
        # A native source card that only exposes a title does not supply a page number.
        return "[" + html.unescape(title) + "]"

    a = re.sub(r"<kb\b[^>]*>", kb, r["answer"], flags=re.I)
    a = re.sub(r"(?i)weknora|paper[- ]?rag|sc[- ]?rag|deepseek(?:-flash)?", "系统", a)
    a = a.replace("\\_", "_")
    a = re.sub(r"(?i)\b[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}\b", "来源ID", a)
    return a.strip()


def export():
    mapping = {}
    unique = {}
    files = sorted((OUT / "raw").glob("*/*/*.json"))
    random.Random(810125).shuffle(files)
    for path in files:
        r = load(path)
        a = normalize(r)
        k = hashlib.sha256((r["question"] + "\n" + a).encode()).hexdigest()[:20]
        record = dict(id=r["id"], question=r["question"], answer=a)
        assert unique.setdefault(k, record) == record
        mapping[str(path.relative_to(OUT))] = k
        dest = OUT / "blind" / f"{k}.json"
        if not dest.exists():
            dump(dest, record)
    dump(OUT / ".local/link.json", mapping)
    print(len(mapping), "trials", len(unique), "blind packets", flush=True)
    return len(mapping)


if __name__ == "__main__":
    export()
