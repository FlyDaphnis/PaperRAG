"""Question authoring only. Never imported by any contestant."""

from paths import DATA, OUT
import json, re, unicodedata
from pathlib import Path
from collections import defaultdict

terms = ["ShapeNet","OpenDRIVE","TensorRT","DGCNN","ResNet-50","RoboSense","Kalman","Velodyne","SUMO","VoxelNet","TorchVision","nuPlan"]
rows = """
F01|哪篇综述的摘要把 LiDAR、摄像头、雷达、GPS 和超声波列在同一个导航感知传感器清单里？它的通讯作者是谁？|SensorSecuritySurvey，Syed Rafay Hasan（接受 Hasan）。|48:1
F02|PointGuard 在实验设置里使用的 ScanNet 点云一共分几类？每个点云有多少个点，每个点有几维？|16 类，每个点云 2048 个点，点为六维。|15:6
F03|我想估算一下 ATLAS 的算力需求。它在训练和单次评估时各用了几块什么型号的 GPU？|训练用 8 块 NVIDIA L40S，单次评估用 1 块 NVIDIA H100。|53:6
F04|哪篇文章把测试效率的提升写成了一个跨数量级的区间，并在摘要里称方法为 D2RL？请给出加速倍数的下限和上限。|DenseRL，下限 1000 倍，上限 100000 倍。科学计数法等值也接受，不接受 103 至 105。|22:1
F05|OHEM 表 2 里只看 VGGM 的两列。FRCN 和 Ours 每次迭代各用多少秒，峰值内存各是多少 G？|FRCN 0.13 秒、2.6 G，Ours 0.22 秒、3.6 G。|1:6
F06|请从 MEMSMirror 的表 2 抄出执行器厚度、反射镜厚度和芯片质量，保留单位。|执行器 100 微米，反射镜 300 微米，芯片 0.5 克。|34:4
F07|读 SAGE 表 5。场景时长和历史时长各几秒？OV 和 EV 的候选数量分别是多少？|场景 9 秒，历史 1 秒，OV 32 个，EV 1 个。|60:18
F08|ExteroceptiveSensors 表 4 给出的 LiDAR 和 Radar 代表性最远量程各是多少？哪一行的鲁棒性评级更高？|LiDAR 200 米，Radar 300 米。Radar 的等级更高。|55:15
F09|PointDistiller 的 Student Latency 部分在哪款显卡上计时？与教师模型相比，8 倍压缩的 PointRCNN 提速几倍？|RTX 2080 Ti，提速 3.4 倍。|25:7
F10|论文中提到的“150 seconds per end-to-end execution”来自哪个项目？它自己的专用模块合计只占总时间的百分之几？|DriveFuzz，6%。|18:12
F11|WangThesis 的学位页写的是哪所大学的什么专业、什么学位？答辩委员会主席是谁？|加州大学尔湾分校（UC Irvine），计算机科学，博士 PhD，Qi Alfred Chen（接受 Chen）。|38:2
F12|LiDARSHIELD 的摘要描述了模型接入服务。具体列出的三个 HTTP 端点名称是什么？|/info、/forward、/gradient，三者齐全。|56:1
X01|对比 PointPillars 和 ComprehensiveStudy 划分 KITTI 的方式。只比较常规实验的训练和验证样本数，两篇一致吗？不要用提交测试榜单时的 mini-val。|两者一致，训练 3712、验证 3769，须明确两篇的对应关系。|5:5 21:8
X02|比较 OHEM 和 PointPillars 的优化器及初始学习率。前者看 PASCAL VOC07 实验，后者看原论文训练配置。|OHEM 用 SGD、0.001。PointPillars 用 Adam、0.0002（2×10^-4）。|1:5 5:5
X03|FuzzSense 说仿真环境大约每秒跑多少帧、相当于每帧多少毫秒？PointPillars 切换到 TensorRT 之前，PyTorch 流水线的频率是多少？请分开回答，别把它们视作同一指标。|FuzzSense 约 30 帧每秒、33 毫秒每帧。PointPillars 的 PyTorch 流水线 42.4 Hz。|44:4 5:7
X04|对照 SAGE 和 MultimodalScenario 的摘要，前者把生成任务重述成了什么问题？后者用什么目标优化生成模型，又用哪类采样过程提高采样效率？|SAGE 为多目标偏好对齐问题。MultimodalScenario 用加权似然最大化与基于梯度的采样。|60:1 7:1
X05|我在整理数据集规模。PointGuard 的 ModelNet40 训练集和测试集各含多少个点云？ComprehensiveStudy 的 Waymo 验证集含多少条序列和多少帧 LiDAR 数据？|ModelNet40 训练 9843、测试 2468 个点云。Waymo 验证集 202 序列、40077 帧。|15:6 21:8
X06|比较 ScenarioSurvey 表 I 里的 HighD 和 Argoverse。再看 PointDistiller 对 KITTI 和 nuScenes 的实验设置。前两者的视角各是什么？后两者的样本共同具备哪两类数据？请区分哪些用于训练。|HighD 为 BEV 鸟瞰，Argoverse 为 FPV 第一人称。KITTI、nuScenes 均有激光雷达点云和图像，仅点云用于训练。|26:8 25:6
X07|比较 MetaLiDAR 和 LiDARSHIELD 的工程实现。前者主要用什么编程语言、约多少行代码？后者的摘要说接入新模型或数据集只需编写什么？|MetaLiDAR 为 Python，约 3900 行。LiDARSHIELD 只需单个加载函数或适配器。|23:10 56:1
X08|把 SAGE 在闭环强化学习实验里用于训练、评估的场景数，与 PointPillars 在提交测试结果前实际用于训练和 mini-val 的样本数并排列出。|SAGE 训练 300、评估 70 个场景。PointPillars 训练 6733、mini-val 784 个样本。|60:22 5:5
X09|请分别读 PointPillars 表 1 和 PointDistiller 表 4。前者的 PointPillars 行在 Moderate 下的 BEV mAP 是多少？后者的 LD、RL 同时启用时 BEV mAP 和 3D mAP 各是多少？不需要比较优劣。|PointPillars 66.19。PointDistiller 的 BEV 69.2，3D 62.1。|5:6 25:6
X10|对照 WraithLOP 与 ShadowHack 的 PDF 封面。它们分别入选第几届 USENIX Security，会议各在哪座城市召开？|WraithLOP 为第 32 届 Anaheim（阿纳海姆），ShadowHack 为第 34 届 Seattle（西雅图）。|28:1 50:1
X11|核对 FuzzSense 和 ScenarioSurvey 两份 PDF 首页印出的 arXiv 版本号及学科分类，各自是 v 几、属于哪个 cs 子类？|FuzzSense 为 v1，cs.CR。ScenarioSurvey 为 v6，cs.RO。|44:1 26:1
X12|对照 CMSCrossModal 与 LidarFooler 的首页出版记录，各自从接收到正式发表间隔几个自然日？列明接收和发表日期，按两日期之差计算。|CMSCrossModal 是 2026-08-18 至 08-20，2 天。LidarFooler 是 2026-10-22 至 10-23，1 天。|54:1 57:1
E01|OHEM 第 5 页在介绍网络架构时给 VGG16 标了哪一个引用号？从文末查出该条目的两位作者姓氏和年份。正文、书目各给一处依据。|[28]，Simonyan 和 Zisserman，2014。|1:5,9
E02|PointPillars 里讲特征编码时，BatchNorm 和 ReLU 分别标了几号参考文献？回到书目，按原顺序给出这两篇的第一作者姓氏。须给正文和书目两处出处。|BatchNorm [10] Ioffe，ReLU [19] Nair。|5:3,9
E03|请把 MultimodalScenario 中 Safety-Gym 环境的正文引用连到文末条目。给编号、第一作者姓氏、arXiv 编号和两处出处。|[45]，Ray，arXiv:1910.01708。|7:5,8
E04|在 DriveFuzz 中找到 ROS 的正文标号，核查文末对应的第一作者及年份。给出正文和书目的页码。|[70]，Quigley，2009 年。|18:2/8,15
E05|PointDistiller 介绍实验数据时怎样标注 nuScenes 的出处？查文末对应条目，给文献编号、第一作者姓氏、会议和年份。正文与条目都要定位。|[3]，Caesar，CVPR 2020。|25:6,9
E06|ScenarioSurvey 讲无人机拍摄的俯视数据时，HighD 使用哪个文献编号？从文末条目确认第一作者姓氏和采集国家，正文和书目各给一处。|[156]，Krajewski，德国。|26:7,16
E07|LiDARSHIELD 在语义分割的实验设置中如何引用 SemanticKITTI？用文末书目核实编号、第一作者和发表会议年份。必须提供两处来源。|[7]，Behley，ICCV 2019。|56:5,6
E08|在 PointGuard 的实验设置中，作者把哪个引用号标给 DGCNN？从文末条目找出第一作者姓氏和期刊名，给出正文和书目两处依据。|[30]，Wang，ACM Transactions on Graphics（TOG）。|15:6,10
E09|读 FuzzSense 第 5 页提及 DeepRoad 与 DriveFuzz 的段落。把它们同时接入框架是已经完成的实验，还是未来设想？请从书目核对这两个工具的引用编号和发表年份，给出两处依据。|是未来设想，DeepRoad [2] 2018，DriveFuzz [6] 2022。|44:5,6
E10|校对 DenseRL 论文的出版记录。PDF 首页页眉印的期刊日期和 Published online 是不是同一天？各是哪天？|不同，期刊页眉 2023 年 3 月 23 日，在线发表 2023 年 3 月 22 日。|22:1
E11|只看 WangThesis 的前两页，第一页标注的开放许可具体是哪一版？第二页显示的学位论文年份与第一页的出版年份一致吗？两页分别给出处。|Creative Commons Attribution 4.0（CC BY 4.0）。两页均为 2024 年。|38:1,2
E12|ATLAS 的 PDF 首页能否直接证明已正式发表在某个会议？请依据版本说明给出 arXiv 完整标识（含 v 号）及对应日期。|不能，标为 Preprint，arXiv:2606.02924v1，2026 年 6 月 1 日。|53:1
N01|我记得 SAGE 附录说从 370 个场景里筛出了 500 个，是这个顺序吗？请给出原集合大小和筛选后数量。|说反了，从 500 个场景中筛出 370 个。|60:18
N02|有人把 PointDistiller 的 KITTI 评测标准写成行人、自行车都是 0.7，汽车是 0.5。请核对 IoU 阈值并纠正。|错误，汽车 0.7，行人和骑行者各 0.5。|25:6
N03|有笔记把 LiDARSHIELD 的 SemanticPOSS 数据集验证序列写成 2、测试序列写成 3。请核对这两个编号。|颠倒，验证为 3，测试为 2。|56:5
N04|LocalSparseness 的文章是在 2024 年 12 月 8 日正式发表的吗？请指出这一天属于哪个环节，并给出实际发表日期。|不是，是收到稿件的日期，实际发表在 2025 年 1 月 13 日。|47:1
N05|我把 ScenarioSurvey 表 II 中 AirSim 和 LGSVL 的后端引擎都记成 Unity 了，是否正确？逐一核对。|错误，AirSim 为 UE4（Unreal Engine 4），LGSVL 为 Unity。|26:9
N06|笔记里写 OBJVanish 是在美国举办的第 43 届 ICML 上发表的。请核对会议举办城市、国家和论文集 PMLR 卷号。|地点不符，韩国首尔，PMLR 第 306 卷。|59:1
N07|仅凭 PointDistiller 摘要，能否算出学生模型训练节省了多少千瓦时电？有数值就给数值，没有请说明。|摘要未披露训练节省电量，不能直接从压缩倍数推算。|25:1
N08|只允许使用 SAGE 的摘要。作者做闭环训练的每一轮，平均实际耗时多少分钟？|未在摘要给出每轮平均分钟数，不推算。|60:1
N09|根据 SensorSecuritySurvey 的摘要，能否确定最初检出的文献条数和去重后保留的条数？请分别说明能否确定。|两个文献筛选数量在摘要中均未披露，明确无法确定即可。|48:1
N10|只看 MEMSMirror 摘要，能否确定器件在水下累计运行多少小时后达到寿命终点？|摘要没有累计运行寿命数据，不能将工作频率当作寿命。|34:1
N11|仅基于 MultimodalScenario 摘要，给出每种算法用了多少次独立重复实验和每组实验的标准差。摘要没写就注明。|摘要未给出这两个量，算法数并非重复次数。|7:1
N12|仅凭 ATLAS 摘要，是否能确定其开源代码使用的具体软件许可证名称和版本？无法确认时请明确说明。|摘要只说明释放代码，没有明确许可证名称和版本。|53:1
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
        for filename in ["lidar-v1", "lidar-blind60", "selected-pilot20-v1"]
        for line in (DATA.parent / filename / "questions.jsonl").read_text().splitlines()
        if line
    }
    assert len({q["question"] for q in questions} - old) == len(gold) == len(questions) == 60
    assert not set(terms) & set("OpenPCDet MMDetection3D AWSIM PointRCNN OpenPCDet-ZZ99 CARLA".split())
    for filename in ("lidar-v1", "lidar-blind60"):
        prior = json.loads((DATA.parent / filename / "gold.json").read_text())
        assert not set(t.casefold() for t in terms) & {o.get("term","").casefold() for o in prior.values() if isinstance(o,dict)}
    assert not (DATA / "sealed.sha256").exists()
    (DATA / "questions.jsonl").write_text(
        "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions)
    )
    (DATA / "gold.json").write_text(json.dumps(gold, ensure_ascii=False, indent=2))
    (DATA / "questions.md").write_text(
        "# 激光雷达论文库第二套独立盲测题\n\n"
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
