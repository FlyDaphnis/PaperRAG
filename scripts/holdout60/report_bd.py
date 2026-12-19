"""Render a compact audit trail and both denominators for the comparison."""

from paths import DATA, OUT
from summary import collect
from blind import load
import analyze as a
from pathlib import Path
import hashlib


def pct(v, n):
    return f"{v/n*100:.1f}%" if n else "—"


def fmt(v, n):
    return f"{v}/{n}（{pct(v,n)}）"


def pp(v, n):
    return f"{v/n*100:+.1f}" if n else "—"


def diff(d, b, metric="strict"):
    return pp(d[metric] - b[metric], b["n"])


def build():
    s, packets, buckets = collect()
    b, d, extra = [s["scores"][k] for k in ("B", "D", "extended")]
    ob, od, ox = [item["overall"] for item in (b, d, extra)]
    cap = s["cap"]
    c = s["comparison"]["B"]
    gold = load(DATA / "gold.json")
    audits = s["audit"]
    mode = s["modes"]
    docs = load(OUT / "B-coverage.json")
    body_count = sum(v["parse_status"] == "completed" for v in docs.values())
    summary_count = sum(v["summary_status"] == "completed" for v in docs.values())
    records = sorted(OUT.glob("probes-*.json"), key=lambda p: int(p.stem.split("-")[1]))
    text = [
        "# 激光雷达论文库新题盲测",
        "",
        "2026 年 12 月 14 日　·　61 篇 PDF　·　1,354 页　·　60 道新题　·　每组每题 3 轮",
        "",
        "[逐题交互对照](comparison.html)　·　[全部评分](trials.csv)　·　[问题](../../data/eval/lidar-holdout60/questions.md)　·　[答案及证据页](../../data/eval/lidar-holdout60/key.md)　·　[预注册](../../data/eval/lidar-holdout60/protocol.md)　·　[离线核查](../../scripts/holdout60/README.md)",
        "",
        f"**首答严格通过率**　WeKnora 为 {fmt(ob['strict'],180)}，完整项目为 {fmt(od['strict'],180)}。严格分差 D−B 为 {diff(od,ob)} 个百分点。首答的核心正确率相差 {diff(od,ob,'correct')} 个百分点。",
        "",
        "## 1　首答成绩",
        "",
        "核心正确要求回答覆盖全部必要事实、条件和归属。严格通过还要求给齐论文和可核对的 PDF 页码。仅引用卡片标题或片段 ID 不算页码。六道限于摘要且确无依据的问题，正确拒答免页码。两组均把调用失败计入分母。",
        "",
        "| 系统 | 核心正确 | 严格通过 | 多数通过 | 三轮全过 | 三轮全失 | 三轮各通过几题 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, o in [("B · WeKnora 快速问答", ob), ("D · 完整项目", od)]:
        text.append(
            f"| {name} | {fmt(o['correct'],180)} | {fmt(o['strict'],180)} | {o['majority']}/60 | {o['all3']}/60 | {o['none']}/60 | {' / '.join(map(str,o['rounds']))} |"
        )
    text += [
        "",
        "| 题型 | B 核心 | D 核心 | B 严格 | D 严格 | 严格差值 D−B（百分点） |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    def compare_group(label, x, y):
        n = x["n"]
        text.append(
            f"| {label} | {x['correct']}/{n} | {y['correct']}/{n} | {fmt(x['strict'],n)} | {fmt(y['strict'],n)} | {diff(y,x)} |"
        )

    for k, name in a.cats.items():
        compare_group(name, b["by_category"][k], d["by_category"][k])
    for k, name in [
        ("non_counts", "去掉统计题"),
        ("linkage", "其中 · 正文书目双出处 E01–09"),
        ("corrections", "其中 · 纠错 N01–06"),
        ("rejections", "其中 · 拒答 N07–12"),
    ]:
        compare_group(name, b[k], d[k])
    text += [
        "",
        "后四行是交叠子集。多数通过指同一题至少有两次严格通过。",
        "",
        f"按每题通过次数比较，D 在 {c['better']} 题领先，与 B 在 {c['ties']} 题持平，在 {c['worse']} 题落后。按 {s['clusters']} 个预注册题族配对重采样 10,000 次，严格分差的描述性 95% 区间为 [{c['ci'][0]:+.1f}, {c['ci'][1]:+.1f}] 个百分点，核心分差区间为 [{c['core_ci'][0]:+.1f}, {c['core_ci'][1]:+.1f}] 个百分点。三轮回答共享考点，不能视作 180 道独立新题。",
        "",
        "## 2　事实、出处与失败分开看",
        "",
        "| 首答 | 正常返回 | 核心正确且来源不足 | 有回答但核心未通过 | 正文前触顶 | 其他异常 | 平均耗时 | P50 | P95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, o in [("B", ob), ("D", od)]:
        lim = o["profiles"].get("output_limit", 0)
        text.append(
            f"| {label} | {o['valid']}/180 | {o['correct']-o['strict']} | {o['valid']-o['correct']} | {lim} | {180-o['valid']-lim} | {o['mean']:.2f} s | {o['p50']:.2f} s | {o['p95']:.2f} s |"
        )
    n = c["matched"]
    text += [
        "",
        f"在双方均正常返回的 {n} 对问答上，B 核心 {fmt(c['matched_core'][1],n)}，D 核心 {fmt(c['matched_core'][0],n)}。B 严格 {fmt(c['both_valid'][1],n)}，D 严格 {fmt(c['both_valid'][0],n)}。这是排除异常的敏感性检查，正文也可能是拒答。",
        "",
        "两组共用 16 个并发槽。B 经过本机 HTTP、原生流水线和 SSE，D 直调问答服务，不含 RQ 排队和网页。耗时包含模型和当时负载，无法分离系统本身与服务波动。WeKnora 接口未提供同口径的完整 Token 用量，不用上限估算费用。",
    ]
    if (OUT / "notes.md").exists():
        text += ["", (OUT / "notes.md").read_text().strip()]
    text += [
        "",
        "## 3　WeKnora 输出预算校准",
        "",
        "只用上一轮在 8,192 Token 档曾出现无正文的七道旧题校准，不使用本轮试题。判断标准是确实返回了正文，内容对错不参与选档。",
        "",
        "| 输出上限 | 旧题有正文 | 输出前触顶 | 记录 |",
        "|---:|---:|---:|---|",
    ]
    for p in records:
        v = load(p)
        text.append(
            f"| {v[0]['budget']:,} | {sum(t['status']=='ok' for t in v)}/{len(v)} | {sum(t['status']=='output_limit' for t in v)} | [校准日志]({p.name}) |"
        )
    text += [
        "",
        f"正式首答 B 统一上限为 {cap:,} Token。只允许对精确匹配正文前用尽预算的提示提高上限。拒答、错误以及未给页码的回答都不重做。首答每条保留，额外共 {s['extra']} 次调用。",
    ]
    if s["extra"]:
        text += [
            "",
            f"按预注册规则，使用每次触顶后拿到的第一份正文替换对应的空答，B 有正文 {ox['valid']}/180，核心 {fmt(ox['correct'],180)}，严格 {fmt(ox['strict'],180)}。D 同样本不变。补测次数和原始记录均列在评分明细中，不作为额外试题。",
        ]
    else:
        text += [
            "",
            "本轮没有正文前触顶的正式试次。无需预算追加，补足后分数与首答相同。",
        ]
    text += [
        "",
        "## 4　证据与评分核查",
        "",
        f"- 两组输入的 61 个文件逐一校验哈希。B 解析完成 {body_count}/61，自动摘要完成 {summary_count}/61。2015_Petit 的自动摘要失败，PDF 正文仍已入库。原生检索保留关键词和向量，父子分块 4096/384。应用与 DocReader 镜像 ID 分别为 4bb0847833ea、1c05092ee665。临时库与日常库隔离。",
        "- D 使用当前结构感知索引、业务提示词 v22、自动路由、全文工具、检索及重排、P0 证据补查与引用校验。问答代码校验值与上轮 P0 回归一致。两组均使用 deepseek-flash、无对话历史、禁用在线搜索。没有测试其他 WeKnora 智能体或新的向量模型。",
        f"- 两套 PDF 提取实现对 12 个统计词共 {sum(g.get('occurrences',0) for g in gold.values())} 次命中逐页一致。D 组 {sum(audits.values())}/36 次工具记录完整覆盖 61 篇且逐页次数正确。最终仍只按用户能看到的回答打分。",
        f"- 去重后 {sum(mode.values())} 份匿名答卷。规则核验 {mode.get('rule',0)} 份，双评一致 {mode.get('double',0)} 份，分歧仲裁 {mode.get('arbitration',0)} 份，另有 {s['decisions']} 份记录了匿名复核。按复核前投票严格得分，B 为 {fmt(ob['unadjusted'],180)}，D 为 {fmt(od['unadjusted'],180)}。保留了[原投票和复核依据](sealed-reviews.json)。",
        "- 评分前隐藏组别和轨迹，规范化来源标签。裁判和被测系统采用同一模型的独立上下文，行文风格也可能泄露来源。通过并不等于额外细节已逐句核实。",
        "- 本轮题目在问答前封存。统计词和考核事实已更换，语料与部分题型沿用原库。不同试卷难度有别，本次无法单独归因给某一项改动，也不代表其他论文集合。",
        "",
        "## 5　逐题严格通过次数",
        "",
        "点击题号可展开三轮对照。按原始首答统计。",
        "",
        "| 题号 | B | D | 问题 |",
        "|---|---:|---:|---|",
    ]
    for q, p in packets.items():
        text.append(
            f"| [{q}](comparison.html#{q}) | {b['by_question'][q]['strict']}/3 | {d['by_question'][q]['strict']}/3 | {p['question']} |"
        )
    (OUT / "report.md").write_text("\n".join(text) + "\n")
    files = [p for p in OUT.iterdir() if p.is_file() and p.name != "archive.sha256"]
    files.extend(Path(__file__).parent.glob("*.py"))
    files.extend(
        [Path(__file__).parent / "compare.html", Path(__file__).parent / "README.md"]
    )
    files = [p.relative_to(Path.cwd()) if p.is_absolute() else p for p in files]
    (OUT / "archive.sha256").write_text(
        "".join(
            f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f}\n"
            for f in sorted(files)
        )
    )


if __name__ == "__main__":
    build()
