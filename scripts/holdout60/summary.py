"""Merge identities only after freezing anonymous judgments. All computation is offline."""

from paths import DATA, OUT
from grade import verify, anonymize
from calibrate import outcome
from blind import load, normalize
from collections import Counter
from pathlib import Path
import analyze as a, json, csv


def collect():
    for file in [
        DATA / "sealed.sha256",
        OUT / "raw.sha256",
        OUT / "extra.sha256",
        OUT / "reviews.sha256",
    ]:
        verify(file)
    reviews = load(OUT / "sealed-reviews.json")
    cal = load(OUT / "calibration.json")
    docs = load(DATA / "manifest.json")
    groups = load(DATA / "families.json")
    seen = {q for g in groups for q in g}
    groups.extend([[q] for q in a.Q if q not in seen])
    assert len(set(k for group in groups for k in group)) == sum(map(len, groups)) == 60
    names = {d["id"]: d["file"].split("_")[1] for d in docs["papers"]}
    extra = sorted((OUT / "extra").glob("*/*/*.json"), key=lambda p: int(p.parts[-3]))
    allrows, buckets, packets = [], {k: [] for k in ("B", "D", "extended")}, {}
    events = Counter()
    audit = {}

    def row(p, arm, t, q):
        r = load(p)
        assert (
            r["arm"] == arm
            and r["id"] == q
            and r["trial"] == t
            and r["question"] == a.Q[q]
        )
        assert r["model"] == "deepseek-flash" and r["index"] == docs["version"]
        if arm == "D" and r["status"] != "error":
            assert r["prompt_version"] == 22
        k, packet = anonymize(r)
        assert load(OUT / "blind" / (k + ".json")) == packet
        v = reviews[k]
        assert v["id"] == q
        trace = r.get("agent_trace") or {}
        stop = trace.get("stop_reason") or r.get("error", "")
        code = "stream_incomplete" if stop == "stream_incomplete" else outcome(r)
        if not packet["answer"]:
            assert v["strict"] == 0 and v["c"] == 0
        trial = dict(
            id=q,
            trial=t,
            arm=arm,
            budget=r.get("budget", cal["budget"] if arm == "B" else ""),
            correct=v["c"],
            sources=v["s"],
            strict=v["strict"],
            unadjusted=v["vote_c"] * v["vote_s"],
            valid=int(code == "ok"),
            status=r["status"],
            outcome=code,
            stop=stop,
            seconds=r["seconds"],
            chat_tokens=None,
            review=k,
            path=str(p.relative_to(OUT)),
        )
        allrows.append(trial)
        steps = trace.get("steps", [])
        if arm == "D":
            events.update(set(s["action"] + "." + s["status"] for s in steps))
            if any("new_regions=" in str(s.get("detail")) for s in steps):
                events["added_evidence"] += 1
            if q[0] == "T":
                tr = r.get("tool_result") or {}
                g = a.gold[q]
                truth = Counter(
                    {
                        (doc, pg): n
                        for doc, pgs in g["pages"].items()
                        for pg, n in pgs.items()
                    }
                )
                actual = Counter(
                    (names.get(m["paper_id"]), str(m["page"]))
                    for m in tr.get("matches", [])
                )
                audit[f"{q}-{t}"] = bool(
                    tr.get("complete")
                    and tr.get("coverage", {}).get("documents_complete") == 61
                    and tr.get("term", "").casefold() == g["term"].casefold()
                    and truth == actual
                )
        trail = "\n".join(
            " · ".join([s["action"], s["status"], s.get("detail") or ""]) for s in steps
        ) or " → ".join(r.get("events", []))
        why = v["note"] or " / ".join(v["reasons"])
        if code != "ok":
            why = {
                "output_limit": "输出正文前耗尽预算",
                "error": "服务调用错误",
                "stream_incomplete": "模型流中断",
                "empty": "未返回正文",
            }.get(code, code)
        view = dict(
            **trial, text=normalize(r) or "无正文", why=why, trail=trail + "\n" + stop
        )
        return trial, view

    for q, question in a.Q.items():
        g = a.gold[q]
        if "pages" in g:
            key = f"{g['documents']} 篇，{g['occurrences']} 次。\n" + "\n".join(
                f"{doc}   p.{', '.join(pgs)}" for doc, pgs in g["pages"].items()
            )
        else:
            key = (
                g["required"]
                + "\n"
                + "　".join(f"{n} p.{pgs}" for n, pgs in g["sources"].items())
            )
        answers = {k: [] for k in buckets}
        packets[q] = dict(question=question, key=key, answers=answers)
        for t in [1, 2, 3]:
            for arm in ["B", "D"]:
                trial, view = row(OUT / "raw" / str(t) / arm / (q + ".json"), arm, t, q)
                buckets[arm].append(trial)
                answers[arm].append(view)
                if arm == "B":
                    spent = trial["seconds"]
                    for p in extra:
                        if p.name != q + ".json" or p.parent.name != str(t):
                            continue
                        assert trial["outcome"] == "output_limit"
                        trial, view = row(p, arm, t, q)
                        spent += trial["seconds"]
                    buckets["extended"].append(dict(trial, seconds=round(spent, 3)))
                    answers["extended"].append(dict(view, seconds=round(spent, 3)))
    assert len(allrows) == 360 + len(extra)
    assert {r["review"] for r in allrows} == set(reviews)
    stats = {}
    for name, rows in buckets.items():
        assert len(rows) == 180

        def subset(fn):
            return a.stats([r for r in rows if fn(r["id"])])

        stats[name] = dict(
            overall=a.stats(rows),
            by_category={k: subset(lambda q: q[0] == k) for k in a.cats},
            non_counts=subset(lambda q: q[0] != "T"),
            corrections=subset(
                lambda q: q.startswith("N") and not a.gold[q]["refusal"]
            ),
            rejections=subset(lambda q: a.gold[q].get("refusal")),
            linkage=subset(lambda q: q.startswith("E") and int(q[1:]) <= 9),
            by_question={q: subset(lambda k: k == q) for q in a.Q},
        )
        for metric in [stats[name]["overall"], *stats[name]["by_category"].values()]:
            metric.pop("chat_tokens_observed", None)
            metric.pop("usage_known", None)
    comparison = {}
    for arm in ["B", "extended"]:
        comparison[arm] = a.compare(buckets["D"], buckets[arm], groups)
        common = [
            (d, b)
            for d, b in zip(buckets["D"], buckets[arm], strict=True)
            if b["valid"] and d["valid"]
        ]
        comparison[arm]["matched_core"] = [
            sum(pair[i]["correct"] for pair in common) for i in range(2)
        ]
        comparison[arm]["core_ci"] = a.compare(
            *[
                [dict(r, strict=r["correct"]) for r in buckets[key]]
                for key in ("D", arm)
            ],
            groups,
        )["ci"]
    s = dict(
        scores=stats,
        cap=cal["budget"],
        extra=len(extra),
        clusters=len(groups),
        comparison=comparison,
        events=events,
        audit=audit,
        decisions=sum(bool(r["note"]) for r in reviews.values()),
        modes=Counter(r["mode"] for r in reviews.values()),
    )

    def compact(o):
        if isinstance(o, dict):
            return {
                k: compact(v)
                for k, v in o.items()
                if k not in ("chat_tokens_observed", "usage_known")
            }
        return o

    s = compact(s)
    (OUT / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=2))
    with (OUT / "trials.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[k for k in allrows[0] if k != "chat_tokens"],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(allrows)
    if not extra:
        for case in packets.values():
            case["answers"].pop("extended")
    payload = dict(
        cats=a.cats, cap=cal["budget"], extra=len(extra), scores=stats, cases=packets
    )
    html = Path(__file__).with_name("compare.html").read_text()
    (OUT / "comparison.html").write_text(
        html.replace(
            "__DATA__",
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace(
                "<", r"\u003c"
            ),
        )
    )
    return s, packets, buckets


if __name__ == "__main__":
    s, packets, buckets = collect()
    for k in ("B", "D", "extended"):
        m = s["scores"][k]
        print(
            k,
            m["overall"],
            [(z["correct"], z["strict"]) for z in m["by_category"].values()],
        )
    print(s["comparison"], s["modes"], s["decisions"])
