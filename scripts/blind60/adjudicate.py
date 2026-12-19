"""Source review prior to joining the grouping key. Keep the unadjusted votes."""

from review import packets, votes, flags, gold
from blind import OUT, dump, load
import re
from collections import Counter


def finalize():
    final = {}
    for key, r, v, vs in packets():
        short = key[:8]
        c, s = v["c"], v["s"]
        reason = ""
        q = r["id"]
        if q == "F03" and c and not s and re.search(r"PDF (?:第 ?[24]|p\.[24])", r["answer"]):
            s = 1
            reason = "十年综述 p.2 与 p.4 均列出六个维度，p.5 给出组合公式。题目不限摘要。"
        if q == "F12" and c and not s and "PDF p.19" in r["answer"] or short == "cc140c2e":
            s = 1
            reason = "MetaLiDAR 第 2 页和第 19 页均直接报告 181,547 个不一致行为。"
        if q == "X04" and c and not s and "PDF p.3" in r["answer"] and "PDF p.2" in r["answer"]:
            s = 1
            reason = (
                "FADE p.2 的 Apollo 6.0 EDU 与 MirrorFailure p.3 表 1 的 Ours 和 Autoware 均已核实。"
            )
        if q == "X12" and c and not s and "PDF p.7" in r["answer"] and "PDF p.2" in r["answer"]:
            s = 1
            reason = "MirrorFailure 第 2、5 页页脚印有第 4 届会议全称，SAGE 第 6、7、36 页页眉均有 ICLR 2026。"
        if short == "785b577d":
            s = 1
            reason = "PointGuard 第 6 页数据集和模型段与 ComprehensiveStudy 第 7 至 8 页数据集段及图 3 可核查两对数据。"
        if short == "c08b63f8":
            s = 0
            reason = (
                "SAGE 的模拟器在第 7 页，回答同时标成 PDF 第 6 页和第 7 页，页码冲突。与 71797f2c 统一。"
            )
        if short in {"38dec521", "38e1cd54", "d70d2d13"}:
            s = 1
            reason = "N12 明确指出摘要未披露单价和币种，按拒答规则无需页码。"
        if short in {"50a99da7", "e12df0f3"}:
            c = 0
            reason = "T05 明确只统计已给片段，未回答全库总数，判定与同类答卷 187af5e5 一致。篇页分保留。"
        if short == "6ef3660e":
            s = 1
            reason = "F10 正确列出 SoKSensorAttacks 第 1 页。试点对象漏答扣核心分。"
        rec = dict(
            id=q,
            c=c,
            s=s,
            strict=c * s,
            vote_c=v["c"],
            vote_s=v["s"],
            mode=["rule", "", "double", "arbitration"][len(vs)],
            note=reason,
            flags=flags(r, v, vs),
            reasons=[vote["why"] for vote in vs] or [v.get("why")],
        )
        final[key] = rec
    assert len(final) == len(list((OUT / "blind").glob("*.json"))) == 571
    return final


if __name__ == "__main__":
    final = finalize()
    print(Counter(v["id"] for v in final.values() if v["note"]))
    for k, v in final.items():
        if v["id"] in ("F03", "F12", "X04", "X12") and v["c"] and not v["s"]:
            print(k[:8], v["id"], v["reasons"][-1])
    dump(OUT / "sealed-reviews.json", final)
