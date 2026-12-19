"""List blind packets that require evidence verification, independent of contestant identities."""

from blind import load, OUT, DATA, dump
import re, sys

gold = load(DATA / "gold.json")


def votes(k):
    def file(j):
        return OUT / "judgments" / str(j) / (k + ".json")

    if file("rule").is_file():
        return load(file("rule")), []
    if not (file(0).exists() and file(1).exists()):
        return None, []
    a, b = [load(file(i)) for i in range(2)]
    if (a["c"], a["s"]) == (b["c"], b["s"]):
        return a, [a, b]
    if not file(2).exists():
        return None, [a, b]
    j = load(file(2))
    return {key: int(sum(v[key] for v in (a, b, j)) >= 2) for key in ("c", "s")}, [a, b, j]


def packets():
    for f in sorted((OUT / "blind").glob("*.json")):
        r = load(f)
        k = f.stem
        v, vs = votes(k)
        if v is None:
            continue
        yield k, r, v, vs


def pages(a):
    return sorted(
        set(
            int(n)
            for n in re.findall(r"(?i)(?:\bp(?:p|age)?\.?\s*|第\s*|页码[：: ]*)([1-9][0-9]{0,2})\b", a)
        )
    )


def flags(r, v, vs):
    a = r["answer"]
    g = gold[r["id"]]
    if not vs:
        return []
    if g.get("refusal"):
        return ["refusal"] if v["c"] != v["s"] or not v["c"] else []
    if "pages" in g:
        return ["counts"] if v["s"] or v["c"] else []
    reasons = []
    if any(x.get("alt") for x in vs):
        reasons.append("alt")
    if v["s"] and not all(
        any(re.search(r"(?<![0-9])" + n + r"(?![0-9])", a) for n in pg.split("/"))
        for seq in g["sources"].values()
        for pg in seq.split(",")
    ):
        reasons.append("missing")
    if (
        not v["s"]
        and v["c"]
        and re.search(r"(?i)(?:p\.?\s*\d+|第?\s*\d+\s*页|页码|p(?:ages?)?\s*\d+)", a)
    ):
        reasons.append("page")
    return reasons


if __name__ == "__main__":
    import collections

    z = collections.Counter()
    for k, r, v, vs in packets():
        reasons = flags(r, v, vs)
        z.update(reasons)
        if not set(reasons) & set(sys.argv[1:]):
            continue
        print(
            k[:8],
            r["id"],
            str(v["c"]) + str(v["s"]),
            pages(r["answer"]),
            ",".join(reasons),
            "|",
            vs[-1]["why"],
        )
    print(z)
