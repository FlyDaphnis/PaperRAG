"""Shared source review for the supplemental run, retaining the initial votes."""

from blind import load, OUT, dump, DATA
import review, re, json, sys
from collections import Counter

gold = load(DATA / "gold.json")
review.OUT = OUT / "supplement"


def label():
    previous = load(OUT / "sealed-reviews.json")
    extra = {}
    for k, r, v, vs in review.packets():
        q = r["id"]
        c, s = v["c"], v["s"]
        a = r["answer"]
        reason = ""
        if gold[q].get("refusal") and c and not s:
            s = 1
            reason = "按原规则，明确拒绝编造时不强制页码。"
        if k[:8] in supplemental:
            c, s, reason = supplemental[k[:8]]
        extra[k] = dict(
            id=q,
            c=c,
            s=s,
            strict=c * s,
            vote_c=v["c"],
            vote_s=v["s"],
            mode=["rule", "", "double", "arbitration"][len(vs)],
            note=reason,
            flags=review.flags(r, v, vs),
            reasons=[x["why"] for x in vs] or [v["why"]],
        )
        if "inspect" in sys.argv and (
            extra[k]["flags"] or (not s and c and re.search("第.{0,6}页|p\\.\\s*\\d+", a, re.I))
        ):
            print(
                k[:8],
                q,
                str(c) + str(s),
                str(extra[k]["flags"]),
                extra[k]["reasons"][-1][:38],
                reason[:17],
            )
    if "save" in sys.argv:
        remaining = {
            f.stem: load(f) for f in (review.OUT / "blind").glob("*.json") if f.stem not in extra
        }
        assert len(remaining) == len(offline) and {k[:8] for k in remaining} == set(offline)
        for k, r in sorted(remaining.items()):
            c, s, note = offline[k[:8]]
            extra[k] = dict(
                id=r["id"],
                c=c,
                s=s,
                strict=c * s,
                vote_c=c,
                vote_s=s,
                mode="offline",
                note="离线复核。" + note,
                reasons=[note],
                flags=[],
            )
    print(len(extra), Counter(d["mode"] for d in extra.values()))
    m = load(OUT / ".local/addlink.json")
    if "save" in sys.argv:
        assert len(m) == 180 and set(m.values()) <= set(previous) | set(extra)
        dump(OUT / "supplement/reviews.json", extra)


supplemental = {
    "23d21861": (
        1,
        1,
        "MEMSMirror 第 5 页表 3 给出空气仿真值 1011 Hz，第 7 页实测水中 342 Hz。两处均可核实。",
    )
}
# Supplemental answers whose double review was interrupted. Values apply only to these frozen packets.
offline = {
    "00593bee": (0, 0, "只统计了给定片段，未确认全库零命中。"),
    "027eba82": (1, 1, "空气与水的数值已纠正。第 5 页仿真和第 7 页实测分别支持两项。"),
    "0317d804": (1, 1, "已区分接受和发表，首页两个日期正确。"),
    "105ac991": (1, 0, "[33]、Zhou 和 Tuzel 正确，书目取自其他论文，缺目标论文第 9 页。"),
    "14566fad": (1, 1, "正确定位 MetaLiDAR 摘要，虽称页码为推断，第 1 页确有此数及含义。"),
    "14afe41b": (1, 1, "三类数值和 FADE 第 14 页均正确。"),
    "1ad60d70": (
        0,
        0,
        "编号和出版类型正确，但断言原文未给 arXiv 编号。第 8 页 [41] 明列该编号，书目定位不确定。",
    ),
    "32e3b856": (0, 0, "缺 DenseRL 一侧的内容和来源。"),
    "33298860": (0, 0, "只在一篇的片段中未找到，无法断定全库零命中。"),
    "4037253d": (0, 0, "未给全库结果，缺页码。"),
    "4a49fc1f": (1, 1, "另一任务 3D 语义分割和第 1 页正确。"),
    "4b614a8a": (1, 1, "3 至 21 毫秒、5.9 毫秒以及两篇摘要页均正确。"),
    "64688ee5": (1, 1, "明确区分 Car 行 439/444 和总体，表在第 6 页。"),
    "6787eb01": (1, 1, "综述、8 项关键发现和受邀人群均见首页。"),
    "69ce413d": (0, 0, "片段统计，未覆盖完整语料与页码。"),
    "887d66d1": (1, 1, "120、607、597 和第 6 页表 1 正确。"),
    "8a5311ea": (1, 1, "30 和 3、两个系统名称与第 1 页正确。"),
    "8c1a7c49": (0, 0, "未提供模拟器、真实数据集和相应依据。"),
    "8f43891b": (1, 0, "Streaming、Mamba 和 1 帧正确，表在第 6 页而非第 5 页。"),
    "924b0a5f": (1, 0, "两表的指标、数据集和骨干均正确，但 OHEM 表 5 在第 8 页。"),
    "993a7567": (1, 1, "十年综述的六个维度和摘要页正确。"),
    "9f87a908": (1, 1, "已纠正为六种，摘要在首页。"),
    "bf3ef055": (0, 0, "缺第二篇的仓库和来源。"),
    "d2318b86": (1, 1, "几何量、目标和 99.17% 均符合两篇摘要，页码正确。"),
    "da361c3c": (1, 0, "两项行数和语言正确，表在第 8 页。"),
    "e6505a03": (0, 0, "未给 FADE 的平台版本和出处。"),
    "e6bc4d3c": (
        1,
        1,
        "原文复核 BeamScanning 第 7 页表 1 明列激光投影和三维成像。两种显微成像应用见 MEMSMirror 摘要。",
    ),
    "fb5264a7": (0, 0, "[39] 年份答成 2013，正确为 2012。正文页应为第 10 页。"),
}
if __name__ == "__main__":
    label()
