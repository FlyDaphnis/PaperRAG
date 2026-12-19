"""Question authoring only. Never imported by any contestant."""

from corpus import DATA, OUT
import json, re, unicodedata
from pathlib import Path
from collections import defaultdict

terms = [
    "Lyft",
    "ModelNet40",
    "Argoverse",
    "PointNet++",
    "PandaSet",
    "Open3D",
    "CenterPoint",
    "LGSVL",
    "Waymo",
    "PyTorch",
    "MinkowskiEngine",
    "nuImages",
]
# Each row contains a new question, core facts, and PDF reference locations.
rows = """
F01|OHEM 在摘要中报告的 PASCAL VOC 2007 和 2012 两个 mAP 分别是多少？|两者按顺序为 78.9%、76.3%。|1:1
F02|3DTC2 摘要给出的车辆检测率、召回率和实时检测频率各是多少？保留不等号。|检测率大于 98%，召回率 91%，频率 41 Hz。|11:1
F03|哪篇论文用 hiPAA 评价物理对抗研究？列出该指标完整的六个维度。|PhysicalAdversarialDecade，即十年综述。有效性、隐蔽性、鲁棒性、实用性、美观性、经济性。|36:1
F04|DriveFuzz 论文将新发现的 bug 分成驾驶系统和模拟器两部分。分别多少个？涉及的两个驾驶系统叫什么？|系统 30 个，CARLA 模拟器另有 3 个。系统为 Autoware 和 CARLA Behavior Agent。|18:1
F05|ShadowCatcher 的表 1 共考察多少个 KITTI 场景？总物体数和标有阴影的数量各是多少？|120 个场景，607 个物体，597 个标有阴影。|17:6
F06|按 DriveFuzz 表 2，Test executor 和 Autoware 额外桥接代码各有多少行、用什么语言？|测试执行器 1125 行 Python，桥接 48 行 Shell 脚本。|18:8
F07|读 ATLAS 表 2，DSVT 这一行的 L2 mAP/mAPH 是多少？排名第几？|74.0/72.1，第 4 名。|53:6
F08|FADE 表 4 中 Rain、Snow、Mist 三类的平均安全违规次数各是多少？|按顺序为 10.2、22.6、0.2。|43:14
F09|只看 BeamScanning 的 PDF 第 2 页，作者认为光学扫描技术朝哪四个方向发展？|大扫描角、高精度、快速响应、小型化。|20:2
F10|哪个研究提出 System Error Propagation Graph？它报告了多少项关键发现？试点用户研究邀请了什么人？|SoKSensorAttacks，8 项关键发现，自动驾驶车辆安全研究人员。|51:1
F11|在 SAGE 的论文中，测试时想连续调整策略偏好时如何组合已有专家？有几个专家，是否要每次重训？|两个相反偏好的专家，推理时线性插值其权重，不用重新训练。|60:1
F12|哪篇研究报告了 181,547 个不一致行为？这个数字指的是模型表现、训练样本数还是论文数？|MetaLiDAR，多个模型出现的不一致行为计数，不是样本量或文献数。|23:1
X01|对照 PointGuard 和 ComprehensiveStudy，两者实证评估各用了哪两套基准数据？把数据集归到各自论文。|PointGuard 用 ModelNet40 和 ScanNet，ComprehensiveStudy 用 KITTI 和 Waymo。|15:1 21:1
X02|比较 ShadowCatcher 和 ShadowAnalyzer 在摘要中报告的处理时间。前者单物体平均耗时区间换算成毫秒，后者平均用时多少毫秒？|前者 3 到 21 ms，后者 5.9 ms。|17:1 49:1
X03|比较 MultimodalScenario 和 SAGE，前者做实验用什么模拟器，后者用什么模拟器以及哪个真实场景数据集？|前者 CARLA，后者 MetaDrive 和 Waymo Open Motion Dataset 或 WOMD。|7:4 60:7
X04|对照 FADE 和 MirrorFailure 的实车部分，前者用的车型或平台版本、后者车辆跑的自动驾驶软件栈分别是什么？|FADE 用 Baidu Apollo 6.0 EDU，MirrorFailure 运行 Autoware。|43:2 58:2
X05|只按 3DShadows 与 ShadowAnalyzer 的摘要，前者能估计障碍物的哪种相对几何量？后者判别的目标是什么，准确率最高多少？|3DShadows 估计相对自车的距离，ShadowAnalyzer 判别幽灵或虚假目标，准确率最高 99.17%。|10:1 49:1
X06|对比 BeamScanning 和 MEMSMirror 的应用背景。前者列出的应用中除了 LIDAR 请举两项，后者指出哪两种显微成像应用？|前者光电检测、空间光通信，后者超声和光声显微成像。|20:2 34:1
X07|对照 DenseRL 和 FADE，前者的增强现实测试把哪些虚拟和真实元素结合起来？后者把哪两类传感器的数据融合起来？|DenseRL 结合模拟背景车辆、真实道路基础设施和真实测试车辆。FADE 涉及摄像头与 LiDAR。|22:1 43:1
X08|在 SoKSensorAttacks 和 ExteroceptiveSensors 的开头，前者列举了哪三类自主平台，后者列出了哪三种作业环境？|前者自动驾驶汽车、地面机器人、无人机。后者航空航天、海洋、地下。|51:1 55:1
X09|比较 PointDistiller 表 5 和 OHEM 表 5。前者在哪个数据集上用哪两个精度指标，后者用的测试集版本和统一骨干网络是什么？|前者 nuScenes，mAP 和 NDS。后者 MS COCO 2015 test-dev，VGG16。|25:7 1:8
X10|只读 ADOPT 与 PointGuard 的摘要。前者评测采用哪个数据集？后者对子采样点云的分类结果如何聚合？|ADOPT 使用 nuScenes，PointGuard 对各子采样点云预测标签进行多数投票。|19:1 15:1
X11|LiDARSHIELD 和 ComprehensiveStudy 的开源仓库分别叫什么？请保留 GitHub 的组织或用户名和仓库名。|alexandrosgk/LiDAR-shield 和 Eaphan/Robust3DOD，可忽略大小写与断行。|56:1 21:1
X12|根据两篇 PDF 的出版信息，MirrorFailure 收录于哪届、什么名称的会议？SAGE 又标注为哪个会议哪一年？|第 4 届 USENIX Symposium on Vehicle Security and Privacy 或 VehicleSec，SAGE 为 ICLR 2026。|58:1 60:1
E01|PointPillars 正文介绍 VoxelNet 时用的文献编号是什么？在书目里查出两位作者姓氏，正文和条目各给一个出处。|[33]，Zhou 和 Tuzel。正文第 1 或 2 页及书目第 9 页。|5:1/2,9
E02|请把 MetaLiDAR 实验部分的 KITTI 数据集引用连到文末条目。给出编号、条目第一作者、年份，以及正文和书目两处依据。|编号 39，Geiger，2012。正文和书目均须定位。|23:10,21
E03|DriveFuzz 第 2 页介绍驾驶模拟器时引用的 CARLA 原论文编号是多少？在文末核查第一作者和年份，给两处出处。|[28]，Dosovitskiy，2017。|18:2,14
E04|ScenarioSurvey 的模拟器比较表中 CARLA 对应什么引擎、哪一个引用编号？文末这个编号的论文名是什么？给出两处页码。|UE4 或 Unreal Engine 4，[140]，CARLA An Open Urban Driving Simulator。|26:9,16
E05|ATLAS 评测模型表里 CenterPoint 和 CenterPoint-4f 是否引用了同一个编号？查出对应参考文献的第一作者与发表会议。两处均须引用。|都为 [28]，Yin，CVPR。|53:6,12
E06|在 LiDARSHIELD 的相关工作中，RangeNet++ 和 CENet 紧邻出现。分别引用几号文献？从参考文献核实两篇的第一作者，分别给正文与书目出处。|RangeNet++ 为 [8] Milioto，CENet 为 [9] Cheng。|56:2,6
E07|OHEM 在 MS COCO 实验部分引了哪个数据集条目？把正文标号与文末条目的题名、年份对应起来并给两处依据。|[21]，Microsoft COCO Common Objects in Context，2014。|1:6/7/8,9
E08|PointDistiller 在实验设置中为 PointPillars 标了哪个引用号？文末该条目第一作者是谁？正文与参考文献都要给出。|[25]，Alex H. Lang 或 Lang。|25:6,9
E09|只看 FADE 第 1 页的 Google Waymo 和 Baidu Apollo 两个示例，能否证明论文同时在这两套系统上完成评测？再看第 2 页，作者实际点名评测了谁？|示例不能推出两者都做了实验。第 2 页明确评测 Baidu Apollo，需要区分举例和实测。|43:1,2
E10|核对 BeamScanning 的封面和第 2 页，第一页的下载时间能否代替正式发表年份？请从正文页给出期刊名、卷号和文章编号。|下载时间不是发表依据。Journal of Physics Conference Series，卷 2501，文章 012019。|20:1,2
E11|核查 MultimodalScenario 的实验设置，作者用的模拟器标了哪一个引用号？参考文献将它列为什么类型的出版物，给出 arXiv 编号和两处页码。|CARLA [41]，arXiv 预印本，编号 1711.03938。|7:4,8
E12|结合 ShadowCatcher 表 1 的 Car 行和 Total 行，能否把 98.9% 当成全部类别的阴影标注率？给出 Car 行分子、分母和该比例的适用范围。|不可以，439/444 只对应 Car 类；需区分总计行。|17:6
N01|有人说 MultimodalScenario 只评估了三种强化学习算法。请按摘要核实，有误则纠正。|否，实际为六种强化学习算法。|7:1
N02|有人把 ADOPT 摘要中的假阳性率写成高于 10%，真阳性率写成低于 85%。原文是否支持？请纠正方向。|否，假阳性率低于 10%，真阳性率高于 85%。|19:1
N03|请核实 MEMSMirror 原始器件的共振频率是在水中 1011 Hz、空气中 342 Hz 吗？不要混入降频版。|否，空气中 1011 Hz，水中 342 Hz。|34:1
N04|LiDARSHIELD 是否只能评价 3D 目标检测？若不准确，补出摘要中的另一项任务。|否，还支持三维语义分割。|56:1
N05|ATLAS 的表 2 把 PHiM 列为多帧 Transformer 吗？请纠正类型、架构、帧数。|否，Streaming，Mamba，1 帧。|53:6
N06|请核实 ExteroceptiveSensors 的首页是否写着 2026 年 9 月 30 日正式发表。列明接收日期与发表日期。|否，2026 年 9 月 30 日接收，10 月 8 日发表。|55:1
N07|仅依据 OHEM 摘要，能否列出训练每次随机初始化的具体种子值？如果没有披露请说明。|未给具体种子，不得臆造。|1:1
N08|只以 ShadowAnalyzer 摘要为证据，处理时间的第 95 百分位和第 99 百分位各是多少？若不能推出请指出。|未披露这两项分位数，不能用均值代替。|49:1
N09|按 PointGuard 摘要，作者最终训练用的优化器具体版本号与初始学习率各是什么？无法确认的项目请明确指出。|两项在摘要均无依据。|15:1
N10|只根据 3DShadows 摘要，能得到障碍物距离预测误差的完整 95% 置信区间吗？如有请给出上下界。|摘要无该区间，不能推测上下界。|10:1
N11|请仅根据 DriveFuzz 摘要确定项目第一笔代码提交的日期和 Git 提交哈希。未披露的字段请注明。|摘要没有首个提交日期及哈希。|18:1
N12|仅根据 MEMSMirror 摘要，论文有没有披露每片晶圆的采购单价和对应币种？请给出可核实的结论。|摘要无采购单价和币种。|34:1
"""


def create():
    docs = json.load(open(DATA / "manifest.json"))["papers"]
    names = [x["file"].split("_")[1] for x in docs]
    raw, other = [json.load(open(OUT / ".local" / f"{kind}.json")) for kind in ("raw", "layout")]
    questions = []
    gold = {}

    def scan(pages, term):
        counts = {}
        for name, ps in zip(names, pages, strict=True):
            for n, t in enumerate(ps, 1):
                text = re.sub(r"[-\u00ad][ \t]*\r?\n[ \t]*", "", t).casefold()
                count = text.count(term.casefold())
                if count:
                    counts.setdefault(name, {})[n] = count
        return counts

    for i, term in enumerate(terms):
        form = [
            "有多少篇论文提到了 {}？请给出总次数和所有命中论文的 PDF 页码。",
            "{} 在多少篇论文中出现过？合计出现多少次？按论文列出全部命中页（PDF 页序）。",
            "请统计 {} 的出现次数、命中篇数，列出各篇名称和所有 PDF 命中页。",
            "全库检索关键词“{}”，给出命中篇数、出现次数、所有来源论文及各自的 PDF 页码。",
        ][i % 4]
        q = form.format(term) + "含书目及网址，忽略大小写，页内断行连字符接续，按字面子串统计。"
        k = f"T{i+1:02d}"
        counts = scan(raw, term)
        assert scan(other, term) == counts
        questions.append(dict(id=k, question=q))
        gold[k] = dict(
            term=term,
            documents=len(counts),
            occurrences=sum(sum(x.values()) for x in counts.values()),
            pages=counts,
        )
    for line in rows.strip().splitlines():
        k, q, required, loc = line.split("|")
        q += " 请注明论文和从 1 起的 PDF 页码。" if not (k.startswith("N") and int(k[1:]) >= 7) else ""
        sources = {}
        for part in loc.split():
            i, pages = part.split(":")
            i = int(i)
            for p in re.split("[/,]", pages):
                assert raw[i][int(p) - 1].strip() and other[i][int(p) - 1].strip()
            sources[names[i]] = pages
        questions.append(dict(id=k, question=q))
        gold[k] = dict(required=required, sources=sources, refusal=k.startswith("N") and int(k[1:]) >= 7)
    old = {
        json.loads(line)["question"]
        for filename in ["lidar-v1", "selected-pilot20-v1"]
        for line in (DATA.parent / filename / "questions.jsonl").read_text().splitlines()
        if line
    }
    assert len({q["question"] for q in questions} - old) == len(gold) == len(questions) == 60
    assert not set(terms) & set("OpenPCDet MMDetection3D AWSIM PointRCNN OpenPCDet-ZZ99 CARLA".split())
    (DATA / "questions.jsonl").write_text(
        "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions)
    )
    (DATA / "gold.json").write_text(json.dumps(gold, ensure_ascii=False, indent=2))
    (DATA / "questions.md").write_text(
        "# 激光雷达论文库独立评测题\n\n"
        + "".join(f"**{q['id']}**　{q['question']}\n\n" for q in questions)
    )
    key = "# 盲测参考答案（不提供给被测系统）\n\n页码按 PDF 文件从 1 起算。斜杠表示可替代页，逗号表示需同时覆盖。\n\n"
    for q in questions:
        k = q["id"]
        g = gold[k]
        key += f"## {k}　{q['question']}\n\n"
        if k[0] == "T":
            key += f"{g['documents']} 篇，{g['occurrences']} 次。\n\n" + "".join(
                f"- {name}　" + "、".join(f"p.{n}（{v} 次）" for n, v in ps.items()) + "\n"
                for name, ps in g["pages"].items()
            )
        else:
            key += (
                g["required"]
                + "\n\n"
                + "　".join(f"{name} p.{pages}" for name, pages in g["sources"].items())
            )
        key += "\n\n"
    (DATA / "key.md").write_text(key)


if __name__ == "__main__":
    create()
