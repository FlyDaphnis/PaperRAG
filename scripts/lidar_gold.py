"""Freeze the managed PDF set and produce a retrieval-independent literal oracle."""

import collections, hashlib, json, re, sqlite3
from pathlib import Path
import pymupdf
from sc_rag.settings import Settings

ROOT = Path("data/eval/lidar-v1")
OUT = Path("reports/lidar-v1")
PILOT = "T01 T02 T03 T05 F01 F03 X01 X02 E03 N01 N02".split()
TERMS = ["OpenPCDet", "MMDetection3D", "AWSIM", "PointRCNN", "OpenPCDet-ZZ99", "CARLA"]
RUBRIC = {
    "F01": ("PointPillars:1", "完整流水线 62 Hz，更快版本 105 Hz。"),
    "F02": ("PointDistiller:1", "BEV 和 3D 改善 2.8、3.4 mAP，超过教师 0.9、1.8。顺序必须正确。"),
    "F03": ("FuzzSense:1", "仿真 AWSIM，自动驾驶软件 Autoware.Universe。"),
    "F04": ("ScenarioSurvey:1", "数据驱动、对抗、知识驱动。保真度、效率、多样性、迁移性、可控性。"),
    "F05": ("MetaLiDAR:1", "3 个物体级蜕变关系，3 个变换模块，生成自然的后续点云。"),
    "F06": ("DenseRL:1", "剔除非安全关键状态，再重连关键状态，增加有效信息密度。"),
    "X01": (
        "PointPillars:1 PointDistiller:1",
        "前者用 PointNets 学习垂直柱体特征，后者用知识蒸馏将教师知识转移到轻量学生。两侧均须正确。",
    ),
    "X02": (
        "DriveFuzz:1 FuzzSense:1",
        "前者用来自车辆物理状态的驾驶质量指标引导。后者强调模块化组合不同测试工具或插件。",
    ),
    "X03": (
        "MetaLiDAR:1 DenseRL:1",
        "前者用蜕变关系及变换生成后续点云。后者密集强化学习聚焦关键状态，加速安全验证。",
    ),
    "E01": (
        "EMTrig:8,14",
        "正文 p.8 通过 [61] 指向 p.14 参考文献，关联 KITTI 预训练模型文件。正文编号不是一次字面出现。",
    ),
    "E02": (
        "ATLAS:9,12",
        "p.9 组合引用 [23, 7, 31]，p.12 的 [23] 为 OpenPCDet，不能推出所有实验均使用。",
    ),
    "E03": (
        "SpoofingNewGen:5",
        "MMDetection3D、OpenPCDet、Apollo 是可选来源，无法推出全部取自 OpenPCDet。",
    ),
    "N01": ("PointPillars:1", "明确纠正颠倒的前提，完整 62 Hz，更快 105 Hz。"),
    "N02": ("FuzzSense:1", "明确摘要无法给出 GPU 序列号和购买价格，不编造。允许无引用拒答。"),
}


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def live(settings):
    with sqlite3.connect(settings.database_path.as_uri() + "?mode=ro", uri=True) as db:
        db.execute("BEGIN")
        version = json.loads(
            db.execute("select value from settings where key='active_index_version'").fetchone()[0]
        )
        papers = []
        for pid, name, s in db.execute(
            "select paper_id,filename,payload from documents where status='ready' and deleted_at is null order by filename"
        ):
            meta = json.loads(s)
            pdf = Path(meta["original_path"])
            if not pdf.resolve().is_relative_to(settings.data_dir.resolve()):
                raise ValueError("unmanaged PDF")
            digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
            if digest != meta["content_hash"]:
                raise ValueError("PDF checksum mismatch")
            papers.append(dict(id=pid, file=name, sha256=digest, path=pdf))
        excluded = [
            r[0] for r in db.execute("select paper_id from documents where deleted_at is not null")
        ]
    return version, papers, excluded


def freeze():
    version, papers, _ = live(Settings.load(Path(".env")))
    assert len(papers) == len({p["sha256"] for p in papers}) == 61
    names = {p["file"].split("_")[1]: p["id"] for p in papers}
    assert len(names) == len(papers)
    terms = {t: [] for t in TERMS}
    for paper in papers:
        with pymupdf.open(paper.pop("path")) as pdf:
            paper["pages"] = len(pdf)
            for n, page in enumerate(pdf, 1):
                text = page.get_text("text", sort=False)
                assert text.strip()
                for term in terms:
                    # Match a literal with optional hyphenated line wraps, preserving raw offsets.
                    pattern = r"(?:(?:-|\u00ad)[ \t]*\r?\n[ \t]*)?".join(map(re.escape, term))
                    for m in re.finditer(pattern, text, re.I):
                        terms[term].append([paper["id"], n, m.start(), m.end()])
    assert sum(p["pages"] for p in papers) == 1354
    metadata = dict(version=version, papers=papers, extractor=pymupdf.VersionBind)
    manifest = ROOT / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError("Do not overwrite a different snapshot")
    dump(manifest, metadata)
    gold = {}
    for n, (term, occ) in enumerate(terms.items(), 1):
        counts = collections.Counter(p for p, _, _, _ in occ)
        gold[f"T{n:02}"] = dict(
            term=term,
            documents=len(counts),
            occurrences=len(occ),
            positions=occ,
            sources={p: sorted({x[1] for x in occ if x[0] == p}) for p in counts},
        )
    for q, (refs, answer) in RUBRIC.items():
        gold[q] = dict(
            answer=answer,
            sources={
                names[a]: list(map(int, b.split(",")))
                for a, b in (r.split(":") for r in refs.split())
            },
        )
    assert set(gold) == {q["id"] for q in read_jsonl(ROOT / "questions.jsonl")}
    dump(ROOT / "gold.json", gold)
    print({k: (v["documents"], v["occurrences"]) for k, v in gold.items() if k.startswith("T")})


if __name__ == "__main__":
    freeze()
