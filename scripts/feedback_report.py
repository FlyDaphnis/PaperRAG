"""Offline reporting for the same-index C/D experiment."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from feedback_eval import BASE, OUT
import structure_report as report


def summarize(packets):
    actions = Counter()
    rates = {}
    drift = {}
    outcomes = {}
    for arm in "CD":
        drift[arm] = {"changed": [], "same_answer": 0}
        for q, case in packets.items():
            before = case["answers"][arm + "_previous"]
            after = case["answers"][arm + "_active"]
            diff = sum(
                a["strict"] - b["strict"] for a, b in zip(after, before, strict=True)
            )
            if diff:
                drift[arm]["changed"].append((q, diff))
            for a, b in zip(after, before, strict=True):
                drift[arm]["same_answer"] += int(a["text"] == b["text"])
                raw = report.load(OUT / a["path"])
                trace = raw.get("agent_trace") or {}
                seen = set()
                for s in trace.get("steps", []):
                    key = s["action"] + "." + s["status"]
                    if (
                        s["action"] == "supplement_retrieve"
                        and "new_regions=" not in s["detail"]
                    ):
                        continue
                    seen.add(key)
                    if arm == "D":
                        actions[key] += 1
                    elif s["action"] in ("subtasks", "reflect", "targeted_search"):
                        raise ValueError("Control arm executed feedback")
                if arm != "D":
                    continue
                assert (
                    trace.get("retrieval_rounds", 0) <= 3
                    or "reflect.started" not in seen
                )
                if (
                    sum(
                        s["action"] == "generate" and s["status"] == "started"
                        for s in trace.get("steps", [])
                    )
                    > 1
                    and "reflect.started" in seen
                ):
                    seen.add("regenerated")
                for event in sorted(seen):
                    row = rates.setdefault(
                        event, dict(n=0, previous=0, active=0, gained=0, lost=0)
                    )
                    row["n"] += 1
                    row["previous"] += b["strict"]
                    row["active"] += a["strict"]
                    row["gained"] += int(a["strict"] > b["strict"])
                    row["lost"] += int(a["strict"] < b["strict"])
                outcomes.setdefault(q, []).append(
                    dict(rounds=trace.get("retrieval_rounds"), steps=sorted(seen))
                )
    return dict(
        actions=actions, matched_trials=rates, changes=drift, questions=outcomes
    )


def breakdown(stats):
    result = [
        "## 证据补检实际触发情况",
        "",
        "下表按本轮 D 组轨迹筛选运行，再取上轮相同题号、相同轮次作配对。一次运行可能有多种动作，每行内部按运行去重。转对、转错均使用严格分。两轮均调用真实模型，未保存补检前的候选答案作为独立对照，因而这些分差包含模型波动。",
        "",
        "| 涉及的动作 | 运行数 | 上轮通过 | 本轮通过 | 转对 | 转错 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, name in [
        ("decompose.started", "模型拆解与覆盖检查"),
        ("decompose.failed", "拆解失败，按论文回退"),
        ("reflect.started", "进入反思补检"),
        ("targeted_search.succeeded", "按缺项在论文内检索"),
        ("expand_neighbors.succeeded", "找到相邻候选块"),
        ("lookup_reference.succeeded", "找到正文与书目的候选配对"),
        ("lookup_reference.partial", "未找到书目配对"),
        ("supplement_retrieve.succeeded", "新证据进入上下文"),
        ("regenerated", "补检后重新生成"),
    ]:
        m = stats["matched_trials"].get(key)
        if m:
            result.append(
                f'| {name} | {m["n"]} | {m["previous"]} | {m["active"]} | {m["gained"]} | {m["lost"]} |'
            )
    return "\n".join(result)


def main():
    report.OLD = BASE
    report.OUT = report.review.OUT = OUT
    report.verify(Path("reports/lidar-blind60/reviews.sha256"))
    for line in (OUT / "runtime.sha256").read_text().splitlines():
        digest, path = line.split("  ", 1)
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    data, packets = report.build(same_index=True)
    stats = summarize(packets)
    (OUT / "actions.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    notes = OUT / "interpretation.md"
    (OUT / "findings.md").write_text(
        (notes.read_text() + "\n" if notes.is_file() else "") + breakdown(stats) + "\n"
    )
    report.report(data, packets, feedback=True)
    print(data["change"], stats["changes"])
    for name, values in data["scores"].items():
        print(name, values["overall"], values["errors"])
    with (OUT / "review.sha256").open("w") as stream:
        for path in sorted(
            [
                *OUT.glob("judgments/*/*.json"),
                *OUT.glob("*.json"),
                OUT / "trials.csv",
                OUT / "raw.sha256",
                OUT / "runtime.sha256",
                OUT / "report.md",
                OUT / "comparison.html",
                *OUT.glob("interpretation.md"),
                *OUT.glob("findings.md"),
                *OUT.glob("tests.txt"),
                *OUT.glob("blind/*.json"),
            ]
        ):
            stream.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}\n")


if __name__ == "__main__":
    main()
