"""Grade a run using recorded reviews. Blank rows are never scored as a win or loss."""

import argparse, csv, json, statistics, math
from pathlib import Path


def summarize(run, review_path):
    with review_path.open(encoding="utf-8-sig") as f:
        grades = list(csv.DictReader(f))
    by_arm = {}
    for review in grades:
        key = review["id"]
        if key == "T01" or not review["correct"] or not review["sources"]:
            continue
        arm = review["arm"]
        if key in by_arm.setdefault(arm, {}):
            raise ValueError((key, arm))
        r = json.loads((run / arm / (key + ".json")).read_text())
        assert r["id"] == key and r["arm"] == arm
        assert review["correct"] in ("1", "0") and review["sources"] in ("1", "0")
        n = int(review["correct"])
        p = int(review["sources"])
        assert r["answer"] or n * p == 0
        tokens = [
            u["total_tokens"] for k, u in r.get("usage", []) if k == "chat" and "total_tokens" in u
        ]
        # A completed empty scan returns without invoking any chat model.
        no_chat = (
            arm == "D"
            and (r.get("tool_result") or {}).get("complete")
            and not r["tool_result"].get("occurrence_total")
            and not r.get("generation_attempts")
            and not any(s["action"] == "classify_intent" for s in r["agent_trace"]["steps"])
        )
        by_arm[arm][key] = dict(
            pass_all=n * p,
            correct=n,
            sources=p,
            seconds=r.get("seconds"),
            tokens=sum(tokens) if tokens or no_chat else None,
        )
    results = {}
    for arm, rows in by_arm.items():

        def bucket(ids):
            data = [rows[k] for k in ids]
            t = sorted(s["seconds"] for s in data if s["seconds"] is not None)
            tok = [s["tokens"] for s in data if s["tokens"] is not None]
            return dict(
                n=len(data),
                ok=sum(s["pass_all"] for s in data),
                correct=sum(s["correct"] for s in data),
                median_seconds=round(statistics.median(t), 2) if t else None,
                mean_seconds=round(statistics.mean(t), 2) if t else None,
                tokens=sum(tok) if len(tok) == len(data) else None,
            )

        results[arm] = dict(
            overall=bucket(rows),
            counts=bucket([k for k in rows if k[0] == "T"]),
            rest=bucket([k for k in rows if k[0] != "T"]),
        )
    pairs = {}
    for arm, rows in by_arm.items():
        if arm == "D" or "D" not in by_arm:
            continue
        overlap = sorted(rows.keys() & by_arm["D"].keys())
        a = [by_arm["D"][k]["pass_all"] - rows[k]["pass_all"] for k in overlap]
        if not a:
            continue
        wins = a.count(1)
        losses = a.count(-1)
        discord = wins + losses
        p = min(
            1, 2 * sum(math.comb(discord, i) for i in range(min(wins, losses) + 1)) / (2**discord)
        )
        pairs["D-" + arm] = dict(
            n=len(a),
            wins=wins,
            losses=losses,
            ties=a.count(0),
            delta_pp=round(100 * sum(a) / len(a), 1),
            mcnemar_exact_p=p,
        )
    return dict(arms=results, paired=pairs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("reviews", type=Path)
    args = ap.parse_args()
    print(json.dumps(summarize(args.run, args.reviews), indent=2, ensure_ascii=False))
