"""Offline paired analysis of the previous and current C/D runs, reusing frozen scoring."""

from collections import Counter
import csv
from pathlib import Path
import sys
import json
import hashlib

from structure_grade import OLD, OUT, verify, blind
import review
import analyze as a

load = blind.load
review.OUT = OUT


def seal():
    prior = load(OLD / "sealed-reviews.json")
    decisions = (
        load(OUT / "decisions.json") if (OUT / "decisions.json").exists() else {}
    )
    sealed = {}
    for k, r, v, vs in review.packets():
        q = r["id"]
        if k in prior:
            sealed[k] = dict(prior[k], reused=True)
            continue
        c, s = v["c"], v["s"]
        note = ""
        if k in decisions:
            c, s, note = decisions[k]
            assert note and c in (0, 1) and s in (0, 1)
        sealed[k] = dict(
            id=q,
            c=c,
            s=s,
            strict=c * s,
            vote_c=v["c"],
            vote_s=v["s"],
            note=note,
            flags=review.flags(r, v, vs),
            mode={0: "rule", 2: "double", 3: "arbitration"}[len(vs)],
            reasons=[t["why"] for t in vs] or [v["why"]],
        )
    assert len(sealed) == len(list((OUT / "blind").glob("*.json")))
    assert set(decisions) <= set(sealed)
    blind.dump(OUT / "sealed-reviews.json", sealed)
    return sealed


def build(*, same_index=False):
    for f in (
        a.DATA / "sealed.sha256",
        OLD / ("review.sha256" if same_index else "reviews.sha256"),
        OLD / "raw.sha256",
        OUT / "raw.sha256",
    ):
        verify(f)
    sealed = seal()
    groups = load(a.DATA / "families.json")
    assigned = {q for g in groups for q in g}
    groups.extend([[q] for q in a.Q if q not in assigned])
    pub = load(OUT / "publication.json")
    summary = {
        "clusters": len(groups),
        "scores": {},
        "change": {},
        "reused": sum(bool(v.get("reused")) for v in sealed.values()),
        "reviews": Counter(v["mode"] for v in sealed.values() if not v.get("reused")),
    }
    rows = {}
    packets = {}
    for k, q in a.Q.items():
        g = a.gold[k]
        if "pages" in g:
            key = f'{g["documents"]} 篇，共 {g["occurrences"]} 次。\n' + "\n".join(
                n + "　" + ", ".join(ns.keys()) for n, ns in g["pages"].items()
            )
        else:
            key = (
                g["required"]
                + "\n"
                + "　".join(n + " p." + ns for n, ns in g["sources"].items())
            )
        packets[k] = dict(question=q, key=key, answers={})
    for era, root in (("previous", OLD), ("active", OUT)):
        a.OUT = root
        a.reviews = load(root / "sealed-reviews.json")
        for arm in "CD":
            name = arm + "_" + era
            results = []
            for q in a.Q:
                bucket = packets[q]["answers"][name] = []
                for i in (1, 2, 3):
                    row = a.read(arm, i, q)
                    r = load(root / row["path"])
                    assert (
                        r["index"] == pub["active" if same_index else era]
                        and r["model"] == "deepseek-flash"
                    )
                    if r["status"] != "error":
                        assert r["prompt_version"] == 22
                    v = a.reviews[row["review"]]
                    trace = r.get("agent_trace") or {}
                    stop = trace.get("stop_reason") or r.get("error", "")
                    row.update(era=era, stop=stop)
                    if root == OLD:
                        row["path"] = f"../{OLD.name}/" + row["path"]
                    results.append(row)
                    bucket.append(
                        dict(
                            text=r["answer"] or "无正文",
                            correct=row["correct"],
                            sources=row["sources"],
                            strict=row["strict"],
                            path=row["path"],
                            why=v["note"] or " / ".join(v["reasons"]),
                            seconds=row["seconds"],
                            stop=stop,
                            trail="\n".join(
                                " · ".join(
                                    [s["action"], s["status"], s.get("detail") or ""]
                                )
                                for s in trace.get("steps", [])
                            ),
                        )
                    )
            rows[name] = results

            def subset(ids):
                return a.stats([t for t in results if t["id"] in ids])

            summary["scores"][name] = dict(
                overall=a.stats(results),
                by_category={
                    cat: subset([k for k in a.Q if k[0] == cat]) for cat in a.cats
                },
                non_counts=subset([k for k in a.Q if k[0] != "T"]),
                tables=subset(["F05", "F06", "F07", "F08", "N05"]),
                errors=Counter(
                    t["stop"]
                    for t in results
                    if t["stop"] not in ("answer_completed", "scan_complete")
                ),
            )
            if era == "previous":
                for metric in ("strict", "correct", "majority", "all3"):
                    assert (
                        summary["scores"][name]["overall"][metric]
                        == (
                            load(OLD / "summary.json")["scores"][arm + "_active"]
                            if same_index
                            else load(OLD / "summary.json")["arms"][arm]
                        )["overall"][metric]
                    )
    # Group the same question IDs on both snapshots, even when a prior trial failed.
    groups_by_route = {}
    table_ids = {"F05", "F06", "F07", "F08", "N05"}
    for q, r in packets.items():
        routes = set()
        for entry in r["answers"]["D_active"]:
            actions = {line.split(" · ")[0] for line in entry["trail"].splitlines()}
            routes.add(
                "混合检索及重排"
                if "rerank" in actions
                else (
                    "全库计数"
                    if "count_matches" in actions
                    else "定向读取" if "read_passages" in actions else "其他"
                )
            )
        label = next(iter(routes)) if len(routes) == 1 else "混合路径"
        groups_by_route.setdefault(label, []).append(q)
    groups_by_route["排除已知的五道表格题"] = [q for q in a.Q if q not in table_ids]
    summary["route_groups"] = {}
    for name, ids in groups_by_route.items():
        summary["route_groups"][name] = dict(
            ids=ids,
            **{
                era: a.stats([t for t in rows["D_" + era] if t["id"] in ids])
                for era in ("previous", "active")
            },
        )
    for arm in "CD":
        summary["change"][arm] = a.compare(
            rows[arm + "_active"], rows[arm + "_previous"], groups
        )
    with (OUT / "trials.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows["C_active"][0]))
        w.writeheader()
        for r in rows.values():
            w.writerows(r)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary, packets


def report(summary, packets, *, feedback=False):
    scores = summary["scores"]
    text = [
        "# 论文知识库结构感知切分回归评测",
        "",
        "2026 年 12 月 14 日 · 61 篇 PDF · 1,354 页 · 同一套 60 题 · 各 3 轮",
        "",
        "[逐题对照](comparison.html) · [评分明细](trials.csv) · [发布记录](publication.json) · [完整性检查](integrity.json) · [运维与复核](operations.md) · [题目](../../data/eval/lidar-blind60/questions.md) · [原评分规则](../../data/eval/lidar-blind60/protocol.md) · [旧版报告](../lidar-blind60/report.md)",
        "",
        "## 问答准确率",
        "",
        "核心正确要求答全关键事实。严格通过还须提供题目要求的论文与 PDF 页码。六道无依据拒答题按原规则免页码。每组分母为 180，模型失败与无输出照计。多数通过指同一题至少两轮通过。",
        "",
        "| 运行 | 核心正确 | 严格通过 | 多数通过 | 三次全过 | 严格通过轮次分布 | 平均耗时 | P95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(n, d=180):
        return f"{n}/{d} · {100*n/d:.1f}%"

    for arm, label in [("D", "完整项目"), ("C", "关闭工具")]:
        for era, version in [("previous", "旧版"), ("active", "新版")]:
            v = scores[arm + "_" + era]["overall"]
            text.append(
                f'| {arm} {label} {version} | {fmt(v["correct"])} | {fmt(v["strict"])} | {v["majority"]}/60 | {v["all3"]}/60 | {" / ".join(map(str,v["rounds"]))} | {v["mean"]:.2f} s | {v["p95"]:.2f} s |'
            )
    text += [
        "",
        "## 逐类严格通过",
        "",
        "| 题型 | D 旧 | D 新 | 变化 | C 旧 | C 新 | 变化 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, name in [
        *a.cats.items(),
        ("non_counts", "去掉统计题"),
        ("tables", "原表格截断五题（子集）"),
    ]:
        data = [name]
        for arm in "DC":
            x, y = [scores[arm + "_" + era] for era in ("previous", "active")]
            b, n = [v["by_category"][k] if k in a.cats else v[k] for v in (x, y)]
            data.extend(
                [fmt(v["strict"], v["n"]) for v in (b, n)]
                + [f'{100*(n["strict"]-b["strict"])/n["n"]:+.1f} 个百分点']
            )
        text.append("| " + " | ".join(data) + " |")
    text += [
        "",
        "## 完整项目按执行路径拆分",
        "",
        "根据新版三轮实际轨迹分组，用相同题号回查旧版，保留旧版调用失败。最后一行为去掉 F05–F08、N05 后的敏感性分析，与上面三组存在重合。这些题的难度不同，组间分差不代表路径本身优劣。",
        "",
        "| D 组路径或子集 | 题数 | 旧版严格通过 | 新版严格通过 | 净增次数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, v in summary["route_groups"].items():
        b, n = v["previous"], v["active"]
        text.append(
            f'| {label} | {len(v["ids"])} | {fmt(b["strict"],b["n"])} | {fmt(n["strict"],n["n"])} | {n["strict"]-b["strict"]:+d} |'
        )
    if (OUT / "findings.md").exists():
        text += ["", (OUT / "findings.md").read_text().strip()]
    text += ["", "## 稳定性与失败记录", ""]
    for arm in "DC":
        d = summary["change"][arm]
        b, n = [scores[arm + "_" + era] for era in ("previous", "active")]
        text.append(
            f'- {arm} 严格通过率变化 {d["delta_pp"]:+.2f} 个百分点，按原考点分族配对重采样 10,000 次，描述性 95% 区间为 {d["ci"][0]:+.2f} 至 {d["ci"][1]:+.2f} 个百分点。按每题通过次数，{d["better"]} 题上升、{d["worse"]} 题下降、{d["ties"]} 题不变。'
        )
        text.append(
            f'- {arm} 执行异常或无有效文本由 {180-b["overall"]["valid"]} 次变为 {180-n["overall"]["valid"]} 次。流式输出中断标记由 {b["errors"].get("stream_incomplete",0)} 次变为 {n["errors"].get("stream_incomplete",0)} 次。双方都有有效文本的 {d["matched"]} 对中，严格通过数由 {d["both_valid"][1]} 变为 {d["both_valid"][0]}。'
        )
    text += [
        "",
        "## 比较边界",
        "",
        "- 上一轮封存答卷和评分作基线。核实 PDF、题目、答案、评分规则和旧答卷哈希，沿用 deepseek-flash、业务提示词版本 22、原调度种子和无历史模式。只重跑受影响的 C、D，两轮共比较 720 份答卷。不同批次的服务负载会影响耗时。",
        "- 新版同时包含参考文献保留、表格读取、结构感知分块、检索标签及证据提示逻辑。题目已经公开，且部分修复针对已知失分案例。本次固定题回归衡量整套变化，不能单独归因于向量重建，也不能作为新题泛化成绩。",
        f'- 按题目和规范化答案去重，复用 {summary["reused"]} 份与上一轮完全相同的匿名答卷评分。新增评审按确定性规则处理 {summary["reviews"]["rule"]} 份、双评一致 {summary["reviews"]["double"]} 份、分歧仲裁 {summary["reviews"]["arbitration"]} 份。独立上下文采用同一模型，评分可能存在偏差。复核依据随答卷保留。',
        "- 上轮 A 通用文件 Agent 严格通过 158/180，B 默认配置 27/180。它们仅作为历史背景，未参与本次重跑。",
        "",
        "## 逐题严格通过次数",
        "",
        "| 题号 | D 旧 → 新 | C 旧 → 新 | 题目 |",
        "|---|---:|---:|---|",
    ]
    for q, r in packets.items():
        values = [
            " → ".join(
                str(sum(x["strict"] for x in r["answers"][arm + "_" + era]))
                for era in ("previous", "active")
            )
            for arm in "DC"
        ]
        text.append(
            f'| [{q}](comparison.html#{q}) | {values[0]} | {values[1]} | {r["question"].replace("|","&#124;")} |'
        )
    if feedback:
        text[0] = "# P0 证据补检回归评测"
        text[4] = (
            "[逐题对照](comparison.html) · [评分明细](trials.csv) · [补检轨迹统计](actions.json) · [方法与限制](../../docs/feedback.md) · [题目](../../data/eval/lidar-blind60/questions.md) · [原评分规则](../../data/eval/lidar-blind60/protocol.md) · [上轮报告](../structure-v3-eval/report.md)"
        )
        i = text.index("## 比较边界")
        text[i + 2] = (
            "- 使用结构感知分块后的 61 篇论文作为对照。新旧均使用同一活动索引、deepseek-flash、业务提示词版本 22、无会话历史、相同调度种子。C 关闭工具，D 启用工具和本次反馈机制。重复运行 C 用于观察波动。各版本各组均为 180 次，旧答卷沿用上轮封存结果。"
        )
        text[i + 3] = (
            "- 新版使用额外的任务拆解与证据检查提示、范围识别、定向补检和按需再生成。比较反映整套改动。题目已公开，部分改动针对既有失分现象，本次只能评估固定题回归。"
        )
        text[i + 5] = (
            "- 评测使用实际服务类和真实模型，绕过网页和 RQ 排队。超时和失败保留在分母。总体耗时受服务负载影响，额外判断的成本包含在此轮统计内。"
        )
    (OUT / "report.md").write_text("\n".join(text) + "\n")
    payload = json.dumps(
        dict(scores=scores, cases=packets, cats=a.cats), ensure_ascii=False
    ).replace("<", r"\u003c")
    template = Path("scripts/structure_compare.html").read_text()
    if feedback:
        template = (
            template.replace("结构感知分块前后对照", "P0 证据补检前后对照")
            .replace("结构感知分块 · 回归对照", "P0 证据补检 · 回归对照")
            .replace("新版 · 结构感知", "新版 · P0 回归")
            .replace("旧版 · 原索引", "上轮 · 结构感知")
            .replace(
                "对照含分块、表格读取与证据处理的共同变化。",
                "两轮共用相同结构感知索引。C 关闭工具，D 开启工具。",
            )
            .replace("'F05',round=0", "'E03',round=0")
        )
    (OUT / "comparison.html").write_text(template.replace("__DATA__", payload))


if __name__ == "__main__":
    data, packets = build()
    report(data, packets)
    print(data["change"])
    for k, v in data["scores"].items():
        print(k, v["overall"], v["errors"])
    with (OUT / "review.sha256").open("w") as f:
        for p in sorted(
            [
                *OUT.glob("judgments/*/*.json"),
                *OUT.glob("*.json"),
                OUT / "trials.csv",
                OUT / "raw.sha256",
            ]
        ):
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n")
