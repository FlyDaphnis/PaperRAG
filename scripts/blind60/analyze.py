"""Offline paired analysis. Read only the frozen trial outputs and sealed grades."""

from pathlib import Path
from collections import Counter, defaultdict
import json, csv, hashlib, random, math
import numpy as np
from blind import DATA, OUT, normalize, load, dump

Q = {
    r["id"]: r["question"] for r in map(json.loads, (DATA / "questions.jsonl").read_text().splitlines())
}
gold = load(DATA / "gold.json")
ids = {p["id"]: Path(p["file"]).stem.split("_")[1] for p in load(DATA / "manifest.json")["papers"]}
cats = {"T": "全文统计", "F": "单篇事实", "X": "跨论文比较", "E": "来源核对", "N": "纠错与拒答"}


def verify():
    for path in (
        DATA / "sealed.sha256",
        OUT / "reviews.sha256",
        OUT / "raw.sha256",
        OUT / "supplement.sha256",
        OUT / "supplement-results.sha256",
    ):
        for row in path.read_text().splitlines():
            digest, name = row.split("  ", 1)
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
                raise ValueError(name)


def read(arm, t, q):
    name = f"raw/{t}/{arm}/{q}.json" if arm != "B8192" else f"supplement/{t}/{q}.json"
    r = load(OUT / name)
    assert r["arm"] == arm and r["trial"] == t and r["id"] == q and r["question"] == Q[q]
    if arm == "D" and q[0] == "T":
        g = gold[q]
        tr = r["tool_result"]
        assert tr["complete"] and tr["coverage"]["documents_complete"] == 61
        assert tr["term"].casefold() == g["term"].casefold()
        expected = Counter({(doc, pg): n for doc, ps in g["pages"].items() for pg, n in ps.items()})
        assert Counter((ids[m["paper_id"]], str(m["page"])) for m in tr["matches"]) == expected
    a = normalize(r)
    key = hashlib.sha256((r["question"] + "\n" + a).encode()).hexdigest()[:20]
    review = reviews[key]
    assert q == review["id"]
    valid = (
        bool(a)
        and "hit the model's per-response output limit before any text was produced" not in a
        and r["status"] != "error"
    )
    assert valid or not review["strict"]
    reason = "ok" if valid else ("output_limit" if "output limit" in a else r["status"])
    usage = r.get("chat_usage") or []
    tokens = (
        sum(u["total_tokens"] for u in usage)
        if usage
        else (
            0
            if arm in ("C", "D")
            and r.get("generation_attempts") == 0
            and not any(
                s["action"] in ["classify_intent", "tool_plan"] for s in r["agent_trace"]["steps"]
            )
            else None
        )
    )
    return dict(
        id=q,
        arm=arm,
        trial=t,
        correct=review["c"],
        sources=review["s"],
        strict=review["strict"],
        unadjusted=review["vote_c"] * review["vote_s"],
        seconds=r["seconds"],
        valid=int(valid),
        outcome=reason,
        status=r["status"],
        chat_tokens=tokens,
        review=key,
        path=name,
    )


def stats(rows):
    byq = defaultdict(list)
    for r in rows:
        byq[r["id"]].append(r["strict"])
    freq = Counter(sum(v) for v in byq.values())
    times = [r["seconds"] for r in rows]
    return {
        **{
            key: sum(r[key] for r in rows)
            for key in ("correct", "strict", "sources", "valid", "unadjusted")
        },
        "n": len(rows),
        "majority": freq[2] + freq[3],
        "all3": freq[3],
        "none": freq[0],
        "stable": freq[0] + freq[3],
        "rounds": [sum(r["strict"] for r in rows if r["trial"] == i) for i in (1, 2, 3)],
        "profiles": dict(Counter(r["outcome"] for r in rows)),
        "mean": round(float(np.mean(times)), 3),
        "p50": round(float(np.median(times)), 3),
        "p95": round(float(np.quantile(times, 0.95)), 3),
        "chat_tokens_observed": sum(r["chat_tokens"] or 0 for r in rows),
        "usage_known": sum(r["chat_tokens"] is not None for r in rows),
    }


def compare(a, b, groups):
    delta = {
        q: sum(x["strict"] for x in a if x["id"] == q) - sum(x["strict"] for x in b if x["id"] == q)
        for q in Q
    }
    rng = np.random.default_rng(12142026)
    sizes = np.array([len(g) for g in groups])
    sums = np.array([sum(delta[q] for q in g) for g in groups])
    samples = rng.integers(0, len(groups), size=(10000, len(groups)))
    ds = 100 * sums[samples].sum(axis=1) / (3 * sizes[samples].sum(axis=1))
    mask = [x["valid"] and y["valid"] for x, y in zip(a, b, strict=True)]
    return dict(
        delta_pp=round(100 * sum(delta.values()) / 180, 2),
        ci=np.quantile(ds, [0.025, 0.975]).round(2).tolist(),
        better=sum(d > 0 for d in delta.values()),
        worse=sum(d < 0 for d in delta.values()),
        ties=sum(d == 0 for d in delta.values()),
        matched=sum(mask),
        both_valid=[sum(x["strict"] for x, ok in zip(r, mask) if ok) for r in (a, b)],
    )


def main():
    global reviews
    verify()
    reviews = load(OUT / "sealed-reviews.json")
    arms = ["A", "B", "C", "D"]
    supplement = OUT / "supplement" / "reviews.json"
    if supplement.exists():
        reviews.update(load(supplement))
        arms.append("B8192")
    trials = {a: [read(a, i, k) for k in Q for i in (1, 2, 3)] for a in arms}
    groups = load(DATA / "families.json")
    covered = [q for g in groups for q in g]
    assert len(covered) == len(set(covered)) and set(covered) <= set(Q)
    groups.extend([[k] for k in Q if k not in covered])
    metrics = {}
    for a, rows in trials.items():
        metrics[a] = dict(
            overall=stats(rows),
            by_category={cat: stats([row for row in rows if row["id"][0] == cat]) for cat in cats},
            negatives=stats([row for row in rows if gold[row["id"]].get("refusal")]),
            corrections=stats(
                [row for row in rows if row["id"][0] == "N" and not gold[row["id"]]["refusal"]]
            ),
            non_counts=stats([row for row in rows if row["id"][0] != "T"]),
        )
    summary = dict(
        arms=metrics,
        clusters=len(groups),
        D_minus={a: compare(trials["D"], trials[a], groups) for a in ["A", "B", "C"]},
    )
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    with (OUT / "trials.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trials["A"][0]))
        w.writeheader()
        for rows in trials.values():
            w.writerows(rows)
    print("clusters", summary["clusters"])
    for a in arms:
        print(a, metrics[a]["overall"])
        print(
            [s["strict"] for s in metrics[a]["by_category"].values()],
            "negative",
            metrics[a]["negatives"]["strict"],
            "correct",
            metrics[a]["corrections"]["strict"],
        )
    print(summary["D_minus"])
    return summary, trials


if __name__ == "__main__":
    main()
