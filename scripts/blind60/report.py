"""Generate the local report and the answer explorer from recorded grades."""

from analyze import main, Q, cats, OUT, load, gold, DATA
from explorer import write
from collections import Counter
import csv

labels = {
    "A": "A　通用文件 Agent",
    "B": "B　WeKnora 默认",
    "C": "C　项目混合检索",
    "D": "D　完整项目",
    "B8192": "补测　WeKnora 8192",
}
summary, trials = main()
write(summary, trials)
metrics = summary["arms"]


def pct(n, total=180):
    return f"{n/total:.1%}"


def over(a):
    return metrics[a]["overall"]


def lines(items):
    return "\n".join(items)


def cases():
    output = [
        "# 逐题核查清单",
        "每格是 3 轮中严格通过的次数。点击题号可定位每道题的评分详情，点击轮次可打开原始回答。",
        "| 题号 | 问题 | " + " | ".join(trials) + " |",
        "|---|---|" + "---:|" * len(trials),
    ]
    details = []
    for k, q in Q.items():

        def score(a):
            return str(sum(x["strict"] for x in trials[a] if x["id"] == k))

        output.append(f"| [{k}](#{k.lower()}) | {q} | " + " | ".join(map(score, trials)) + " |")
        details.extend(
            ["", f"## {k}", "", q, "", "|组别 | 第一轮 | 第二轮 | 第三轮 |", "|---|---|---|---|"]
        )
        for a in trials:
            vals = [
                f"[{x['correct']}/{x['sources']} · {x['seconds']:.2f} s]({x['path']})"
                for x in trials[a]
                if x["id"] == k
            ]
            details.append(f"| {labels[a]} | " + " | ".join(vals) + " |")
    (OUT / "cases.md").write_text(
        "\n".join(
            output + ["", "各轮用「核心分 / 来源分 · 耗时」表示，须两项均为 1 才严格通过。"] + details
        )
        + "\n"
    )


cases()
primary = "ABCD"
table = lines(
    f"|{labels[a]}|{s['correct']}/180 · {pct(s['correct'])}|**{s['strict']}/180 · {pct(s['strict'])}**|{s['majority']}/60|{s['all3']}/60|{s['mean']:.2f}|{s['p50']:.2f}|{s['p95']:.2f}|"
    for a in primary
    for s in [over(a)]
)
breakdown = lines(
    f"|{name}|" + "|".join(str(metrics[a]["by_category"][k]["strict"]) for a in primary) + "|"
    for k, name in cats.items()
)
paired = lines(
    f"| D 减 {a} | {p['delta_pp']:+.1f} | [{p['ci'][0]:+.1f}, {p['ci'][1]:+.1f}] | {p['better']} / {p['ties']} / {p['worse']} |"
    for a, p in summary["D_minus"].items()
)
stability = lines(
    f"|{labels[a]}|{' / '.join(map(str,s['rounds']))}|{s['all3']}|{s['none']}|{60-s['stable']}|{s['stable']}/60|"
    for a in primary
    for s in [over(a)]
)
counts = lines(
    f"| {k} | {g['term']} | {g['documents']} | {g['occurrences']} | {sum(len(x) for x in g['pages'].values())} | "
    + " / ".join(str(sum(x["strict"] for x in trials[a] if x["id"] == k)) for a in primary)
    + " |"
    for k, g in gold.items()
    if k.startswith("T")
)
supp = "补充实验运行中，不纳入主实验。"
if "B8192" in trials:
    b = over("B8192")
    supp = f"""在主试验所有判分封存后，只将本机 WeKnora 原生快速问答的输出上限覆盖为 8,192。对同一批 60 题重新完成三轮，仍使用同一库、同一模型、相同题序和评分规则。原始成绩全部保留。单独跑 B 的并发为 10，主实验四组共享 16 个并发槽，耗时不能作严格配对。

| WeKnora 输出预算 | 核心正确 | 严格通过 | 正文前耗尽预算 | 其他请求失败 |
|---|---:|---:|---:|---:|
| 默认 1,024 | 32/180 | 27/180（15.0%） | 135 | 2 |
| 追加 8,192 | {b['correct']}/180（{pct(b['correct'])}） | {b['strict']}/180（{pct(b['strict'])}） | {b['profiles'].get('output_limit',0)} | {b['profiles'].get('error',0)} |

补测第 3 轮 [N11](supplement/3/N11.json) 和 [X08](supplement/3/X08.json) 收到 DeepSeek HTTP 402 余额不足，均保留并计入失败。已停止付费调用，未重跑这两题。主实验 720 次问答和评分已在此前封存，未受影响。补测结束后，已恢复该临时实例的预算设置，并清理了隔离实例。

补测有 37 份与已评分的主实验答卷相同，沿用原分数。其余 143 份中，109 份模型双评一致，4 份经第三次判断，2 份无正文按规则计零。余额不足后，剩余 28 份由本次助手按照同一标准离线核对，没有额外模型双评，记为 offline。复核时已知属于补测组。[补测判分与依据](supplement/reviews.json) · [补测结果哈希](supplement-results.sha256)

追加组按全文统计、单篇事实、跨论文比较、来源核对、纠错与拒答的顺序，严格通过次数依次为 {'、'.join(str(z['strict']) for z in metrics['B8192']['by_category'].values())}，每类分母 36。输出上限变化后，严格通过率改变了 {(b['strict']-27)/1.8:+.1f} 个百分点。这是事后追加的配置敏感性检查，不能当作第五个预注册组，也不宜把该差值都归因于单一参数。[追加计划](supplement-plan.md) · [逐次成绩](trials.csv)"""
report = f"""# 61 篇激光雷达论文上的四组独立新题测试

2026 年 12 月 14 日 · 1,354 页 · 60 个新问题 · 每题三轮 · 主实验 720 次问答

**完整项目 D 严格通过 115/180（63.9%），低于通用文件 Agent A 的 158/180（87.8%），高于关闭工具的项目 C 的 82/180（45.6%）。** 统计题以外，D 比 C 少通过 3 次。上轮调优题 10/10 没有在新题上复现。这里的 A 是 deepseek-flash 配独立文件工具，B 是本地 WeKnora。没有实测 ChatGPT、Gemini 或 DeepSeek 官方客户端。

[交互式逐题对照](explorer.html) · [逐题与原始回答](cases.md) · [60 题](../../data/eval/lidar-blind60/questions.md) · [答案与证据页](../../data/eval/lidar-blind60/key.md) · [预注册规则](../../data/eval/lidar-blind60/protocol.md)

## 1　同题表现

每个系统 180 次，每题三次，按题等权。核心分考查事实和完整性，严格通过还要求符合题意的文献及 PDF 页码。正确拒绝未披露信息的六道题免页码。多数通过为同题三次中至少两次严格通过。最后三列单位均为秒。

|系统|核心正确|严格通过|多数通过|三次全过|平均|P50|P95|
|---|---:|---:|---:|---:|---:|---:|---:|
{table}

**必须单独看 B 的配置。** 该镜像默认正文生成预算为 1,024，135 次在写出任何正文前用尽预算，另有 2 次流中断。默认组只有 43 次返回有效文本。该成绩反映当前端到端配置，不能用于断言 WeKnora 的检索能力只有 15%。预算补测见第 4 节。

### 严格通过的次数

每类 12 题 × 3 轮，以下各格分母均为 36。

|题型|A 文件工具|B 平台默认|C 混合检索|D 完整项目|
|---|---:|---:|---:|---:|
{breakdown}

- **D 对 A**　少通过 43 次。来源核对少 28 次，单篇事实少 13 次，跨论文少 5 次，纠错与拒答少 2 次，统计多 5 次。项目的明显优势集中在可程序化核验的穷举任务。
- **D 对 C**　统计多 36 次，单篇事实少 4 次，跨论文多 3 次，来源核对少 5 次，纠错与拒答多 3 次。排除统计后，D 为 79/144（54.9%），C 为 82/144（56.9%）。工具开关还会改变路由、指定范围读取和引用校验，不能把差异解释为只多用了一个工具。
- **纠错和拒答分开看**　D 的无依据拒答 18/18，纠错 15/18。C 在同两类分别为 18/18 和 12/18。证据不足提示可以满足拒答题，不能算作可回答问题的正确答案。

## 2　为何失分

|可复核案例|实际发生的情况|建议优先验证的改动|
|---|---|---|
|[E03](raw/1/D/E03.json)　正文到书目|用户既点名 DriveFuzz 第 2 页，又要求找文末条目。路由只读第 2 页，能识别 [28]，没有补读第 14 页。A 三次通过，D 三次均未通过。|把正文、书目分别作为证据目标。沿同文献编号补读并校验两处。|
|[F05](raw/1/D/F05.json)、[F06](raw/1/D/F06.json)、[F07](raw/1/D/F07.json)、[F08](raw/1/D/F08.json)、[N05](raw/1/D/N05.json)　表格|五题共 15 次，D 全未通过。页码定位正确，但章节正则匹配到表单元格。DriveFuzz 表 2 的“440”与下一行“Python”被当成新标题，送入模型的表格只有 108 字符。ATLAS 表 2 在第二个模型前终止，DSVT 和 PHiM 行均不可见。|表格使用版面边界和行列提取，保留表头与整行。限制普通章节正则在表内生效。|
|[X09](raw/1/D/X09.json)　两个表 5|请求同时提及 PointDistiller 表 5 和 OHEM 表 5。执行记录只锁定第一篇，遗漏了后半句的第二个来源。|先列出全部「论文、区段」对，再按目标分别取证，生成前检查覆盖率。|
|[E06](raw/1/D/E06.json)　模型与文献消歧|单篇论文中的两条引用触发 ambiguous_source。该题关闭工具的 C 三次通过，D 三次失败。|区分主题论文、模型名和被引用论文，歧义时尝试有界核实。|
|[T09](raw/1/D/T09.json)　全文计数|Waymo 在 24 篇中出现 175 次，D 三轮都交付完整页表。|保留确定性扫描，将高频词、大表和零命中纳入回归。|

这些案例对应可观察到的错误，不代表所有遗漏都来自同一环节。[表格边界](table-audit.json)用同一版本的原 PDF、原解析器离线复核，未修改生产代码，也没有按改进建议重写本轮答案。

## 3　重复性与配对差值

|系统|每轮通过数（分母 60）|三次全过|三次全败|有波动|三次得分一致|
|---|---:|---:|---:|---:|---:|
{stability}

D 有 21 题三轮均失败，2 题结果波动。单纯重试难以弥补固定的证据遗漏。一致率包含持续失败，不衡量答案质量。

|严格通过率差值|百分点|95% 区间（百分点）|按题胜 / 平 / 负|
|---|---:|---:|---:|
{paired}

每题先对三轮求均值，再比较相同题目。按预先固定的 39 个题族聚类重采样 10,000 次，种子 12142026，取 2.5% 与 97.5% 分位。区间反映本题库的抽样波动，未覆盖模型裁判偏差、平台设置、云端版本漂移等系统性误差。试题出自同一批文献且分布人为均衡，不外推到其他论文库。

## 4　WeKnora 的输出预算补测

{supp}

## 5　全文统计复核

两套独立 PDF 文本提取流程 PyMuPDF、Poppler pdftotext -raw 对全部 12 个关键词的逐篇逐页次数一致。共 433 处、239 个「词、文档、页」组合，包含两个零命中词。大小写不敏感，页内行尾连字符接续，含书目和 URL，字面子串匹配。D 的 36 份全文结果均扫描完整 61 篇，工具明细逐个文档页的次数也全部对齐。27 次直接扫描，9 次先调用模型判断意图。

|题号|词|篇|次|文档页|A / B / C / D 通过次数|
|---|---|---:|---:|---:|---|
{counts}

## 6　方法、资源与限制

- **覆盖与版本**　只用已发布清单。项目索引 7b7f3fc0-5200-4ab1-a5ed-ccf7179c19c4，网页提示词版本 22。C、D 按相同配置调用问答服务，独立会话，无历史。A 沿用首轮本地文件工具，B 使用 WeKnora 原生快速问答。各组聊天模型均为 deepseek-flash，平台各自的系统指令、工具权限和上下文预算保留。未接外部联网搜索。
- **B 组建库**　新建隔离容器，应用镜像 ID 前缀 25b20959b745，DocReader 为 8c71ec3cc2e2，ParadeDB 0.25.11。与项目使用相同的 text-embedding-v4 和 qwen3-rerank 配置，父子块 4096/384。约 421 秒完成入库，含限流重试与轮询。61 份文件均有索引，16,723 条向量记录。Petit 的自动摘要失败，正文有索引。预检发现 ParadeDB 在排除生成问题行时不兼容，入库后通过内置检索开关避免该过滤条件，生成问题向量为 0。正式问答前仅使用旧题预检。[文档状态](B-coverage.json)
- **计时与失败**　全局并发 16，每轮随机交错，不包含 UI 渲染和项目队列等待。A 有 13 次用完调用次数、6 次用完轮数。B 有 135 次生成上限和 2 次断流，C 有 2 次请求异常，D 有 1 次请求异常。这些保留为失败。并发和模型服务波动会影响时延，不能直接与此前低并发旧题试测比较。
- **用量**　A 记录到 2,393,322 个聊天 Token（180/180），C 为 1,507,530（174/180），D 为 749,573（179/180），B 的接口没有完整用量数据。缺失值不记为零。这里不含嵌入、重排和判分开销，未获取实际账单，无法确认本轮扣费金额。A、C、D 复用原文件与已有索引，没有做同等条件的离线建库计时。
- **评分**　57 个输入与实现文件哈希已复核。相同问题的相同最终文本合并后为 571 份答卷，28 份由精确表格校验或空输出规则处理，543 份用两套指令在独立上下文评分。两轮模型判断有 14 份存在分歧，由第三次独立调用裁决。揭示组别前对等价原文、页码矛盾、拒答和范围问题复核。完全相同答卷沿用同一分数。未进行等价页等复核前，四组严格通过数依次为 154、24、73、103，复核后为 158、27、82、115。
- **盲测边界**　题目由本次评测方阅读原 PDF 后编制，已排除上轮原题和直接重复的考点。同一论文仍可能出现多次。被测端不读取答案，裁判不接收分组、轮次与轨迹。评分方采用同一系列模型的多次独立调用，未安排独立人工双评。写作与引用格式可能暴露来源。判断的是必要事实和题目指定来源，未逐句评估额外扩写，不能据此推导全文无幻觉。
- **数据文件**　[逐次结果](trials.csv) · [分项汇总](summary.json) · [主实验盲评](sealed-reviews.json) · [预注册摘要哈希](../../data/eval/lidar-blind60/sealed.sha256) · [原始结果哈希](raw.sha256) · [离线计算脚本](../../scripts/blind60/analyze.py)。在项目工作树执行 `.venv/bin/python scripts/blind60/report.py` 可离线复核及重新生成报告。
"""
(OUT / "report.md").write_text(report)
