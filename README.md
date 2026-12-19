# PaperRAG · 可溯源的论文问答与跨文献分析

PaperRAG 是面向个人论文库的 **Agentic RAG** 系统。上传文本型 PDF 后，可以按页核对实验细节、统计术语在全库的分布，也可以让模型多轮查阅不同论文，比较各自的方法和结论。

**留出题评测**　61 篇论文，60 道题，每题 3 轮。核心事实正确率 **87.8%**，同时满足事实与引用要求的严格通过率 **84.4%**。[查看分题型结果与局限](#评测效果)

[编排流程](#agentic-rag-编排流程) · [技术架构](#技术架构) · [评测效果](#评测效果) · [快速部署](#快速部署) · [源码导读](docs/architecture.md)

## 同一个关键词，三种查法

研究者问“哪些论文提到了 OpenPCDet”和“哪些论文使用了 OpenPCDet 分发的预训练权重”，需要的证据不同。参考文献中的工具名足以证明前者，后者还需要检查实验设置和模型来源。

| 你可以这样问 | 执行路径 | 如何核对答案 |
| --- | --- | --- |
| “MetaLiDAR 在实验中用 OpenPCDet 做了什么？” | 常规问答 | 按论文和页码回看支撑结论的原文片段 |
| “有多少篇论文提到了 OpenPCDet？一共出现几次？” | 全文统计 | 分别查看命中篇数、出现次数、各篇页码和扫描完整性 |
| “对比不同论文如何使用 OpenPCDet，哪些明确交代了预训练权重的来源？” | 深度检索 | 逐篇核对方法与实验正文，区分使用框架、获取权重和仅列书目 |

**为什么要单独做全文统计？** 在[留出题 T08](data/eval/lidar-holdout60/key.md?plain=1#L78) 中，任务是找全 `Velodyne` 的出现位置。WeKnora 快速问答首轮在召回的 9 篇中统计到 34 次。PaperRAG 扫描 61 篇论文，确认 **28 篇、131 次**。Top-K 排名能决定先读哪篇，但无法证明剩下的论文里没有这个词。

## Agentic RAG 编排流程

[问答入口](src/sc_rag/answering.py) 先解析用户指定的论文、页码、章节或表格。明确的阅读范围优先处理。对未限定范围的问题，[路由器](src/sc_rag/agent/routing.py) 先用规则识别字面统计。自动模式下，只有带全库意图且规则无法判定的请求才交给模型分类，分类失败则回退到常规问答。用户也可以手动选择深度检索。

### 1. 常规问答，先找相关段落，再核对引用

- **召回与排序**　[混合检索器](src/sc_rag/retrieval/hybrid.py) 并行运行本地 BM25 和 Qdrant 向量检索。RRF 按两路排名融合候选，去重后可调用 Rerank 重排，再用 MMR 减少内容重复，限制单篇论文占用的名额。
- **恢复上下文**　从命中的子块回捞父块，合并相邻内容、过滤近重复段落。[证据选择](src/sc_rag/qa/evidence.py) 默认保留最多 10 块、合计 14,000 字符。模型按本次请求的片段编号引用证据。
- **补证与校验**　符合条件时，[补检模块](src/sc_rag/agent/grounding.py) 按论文和缺失字段定向回查。首轮草稿仍有缺项时，最多补证重答一次。输出格式或引用不合法时，另有一次[结构化修复](src/sc_rag/qa/generation.py)机会。系统用 [Pydantic](src/sc_rag/qa/validation.py) 校验输出结构，再将引用绑定到论文、PDF 页码和原文。证据不足时说明缺口或拒答。

### 2. 全文统计，由程序核算覆盖范围

[统计模块](src/sc_rag/agent/fulltext.py) 逐页匹配可见论文中的字面词，忽略大小写，处理页内断行连字符，计入网址和参考文献。程序分页收集命中，核对提取状态、分页进度和数量。遇到缺页、超时或分页未完成时，会标明结果不完整。图片中的文字和跨页断开的词可能漏检。

### 3. 深度检索，由模型选工具，程序控制执行

模型通过 Function Calling 提出工具名和参数。[执行器](src/sc_rag/agent/executor.py) 校验请求、拦截重复调用，将结果交回模型决定下一步。例如，检索到一篇论文只在书目中提及工具时，模型可以继续查找正文里的引用编号，再读取对应的实验段落。

| 工具 | 这一步要解决的问题 |
| --- | --- |
| `search_papers` | 哪些论文最值得先读？按相关性返回候选和预览。 |
| `search_fulltext` | OpenPCDet 在哪些页出现？定位具体位置，也能限定论文范围。 |
| `read_passages` | 相邻原文说的是框架、权重还是文献条目？按 PDF 页码和偏移读取上下文。 |

[探索循环](src/sc_rag/agent/exploration.py) 将已读片段送回问答模块生成带引用的结论。探索阶段最多 **6 轮、12 次工具调用、120 秒**，每轮开始检查 60,000 字符的对话预算，连续两轮没有新增证据也会停止。跨篇比较可能只覆盖部分论文，需要完整计数时应走全文统计。

网页和 [MCP Server](src/sc_rag/mcp_server.py) 复用[同一套只读工具](src/sc_rag/tools/corpus.py)。可通过 [stdio 接入 Codex](docs/mcp-server.md)，由客户端模型决定调用顺序。

## 技术架构

单机部署，FastAPI 提供业务接口，Redis + RQ 将入库和问答分配给独立 Worker。SQLite 保存业务状态，Qdrant 保存向量。下图按行展示网页请求、问答、文档处理和 MCP 访问路径。

![PaperRAG 的问答、入库与 MCP 调用路径](docs/architecture.svg)

| 模块 | 关键实现 |
| --- | --- |
| [PDF 解析与分块](src/sc_rag/ingestion/parent_child.py) | 默认用 PyMuPDF 提取文本并保留 PDF 页码映射。按章节和段落切分，单独标记参考文献，识别表格范围。默认父块 4,096 字符、子块 384 字符，仅对子块建立向量索引。 |
| [文档与索引版本](src/sc_rag/ingestion/publication.py) | 支持上传查重、删除和重建。每次发布将文本、BM25 数据和 Qdrant 集合绑定到同一版本，校验通过再切换。新版本构建失败时旧版本仍可查询。 |
| [会话与恢复](src/sc_rag/durable_events.py) | SQLite 为每次运行按序保存阶段事件、草稿和最终结果，Redis 通知订阅者。SSE 断线后按 `Last-Event-ID` 补发，已中断的模型调用需重新发起。 |
| [交互与观测](ui/managed.py) | Streamlit 展示历史会话、引用证据和执行轨迹，支持[编辑提示词](docs/prompt-settings.md)。可选接入 [Langfuse](src/sc_rag/observability.py) 追踪检索、重排、模型耗时与用量。 |

## 评测效果

在同一批 **61 篇激光雷达论文、1,354 页 PDF** 上，使用 60 道未参与本轮调优的留出题，每题独立开启新会话作答 3 轮。两组均使用 `deepseek-flash`，关闭联网检索。每组共 180 次首答，调用失败计入分母。

| 系统 | 核心事实正确率 | 严格通过率 | 三轮均严格通过 |
| --- | ---: | ---: | ---: |
| WeKnora 原生快速问答 | 108/180（60.0%） | 82/180（45.6%） | 22/60 题 |
| **PaperRAG 自动模式** | **158/180（87.8%）** | **152/180（84.4%）** | **50/60 题** |

**核心事实正确**要求必要事实、单位、条件和归属正确。**严格通过**还要求给齐可核对的论文及 PDF 页码。限定摘要且确实无依据的 6 道题，正确拒答可免页码。

| 题型 | PaperRAG 严格通过 | WeKnora 快速问答严格通过 |
| --- | ---: | ---: |
| 全文统计 | 36/36 | 0/36 |
| 单篇事实 | 24/36 | 25/36 |
| 跨论文比较 | 26/36 | 9/36 |
| 来源核对 | 30/36 | 23/36 |
| 纠错与拒答 | 36/36 | 25/36 |

PaperRAG 多通过 70 次，严格通过率高 **38.9 个百分点**（按原始计数计算），其中 36 次来自全文统计。去掉统计题后，两组分别为 **116/144（80.6%）** 和 **82/144（56.9%）**。单篇事实题上，PaperRAG 少通过 1 次。例如 [F04](data/eval/lidar-holdout60/questions.md) 要求根据摘要线索反查论文，系统误以为用户必须先提供论文名，三轮均在检索前要求澄清。

**结果边界**　这是指定题集、配置和当时版本的端到端对照。三轮复用了同一批考点。评审匿名化后由同一模型在独立上下文中打分，结合规则核验和争议复核。结果不能单独归因于某个模块，也不能外推到其他语料或 WeKnora 的其他模式。

[评测协议](data/eval/lidar-holdout60/protocol.md) · [论文清单与校验值](data/eval/lidar-holdout60/manifest.json) · [60 道题](data/eval/lidar-holdout60/questions.md) · [参考答案与证据页](data/eval/lidar-holdout60/key.md) · [实验脚本](scripts/holdout60/)

仓库提供题目、评分依据和实验代码。原始 PDF、模型答卷及私有运行数据未随仓库发布，完整复跑需自备对应语料和模型服务。

## 快速部署

推荐用 **Docker Compose 2.24.4 或更高版本** 启动单机受管模式。Redis、Qdrant、API、网页、任务调度器和两个 Worker 随配置一起启动，SQLite 无需单独安装。

### 1. 获取代码

```bash
git clone https://github.com/FlyDaphnis/PaperRAG.git
cd PaperRAG
cp .env.example .env
```

### 2. 配置模型

在项目根目录编辑 `.env`。使用兼容 OpenAI Chat Completions 的服务，替换以下占位值。深度检索需要模型支持 Function Calling。基础地址不包含末尾的 `/chat/completions`。

```dotenv
OPENAI_BASE_URL=https://your-provider.example/v1
OPENAI_API_KEY=your-api-key
OPENAI_MODEL_ID=your-chat-model
```

默认使用本地 `intfloat/multilingual-e5-small` 向量模型，首次加载需要联网下载。重排和 Langfuse 默认关闭。若改用云端向量服务或开启重排，在[配置模板](.env.example)中找到对应变量并修改 `.env`。

| 可选功能 | 配置 |
| --- | --- |
| 云端向量化 | 设置 `SC_RAG_EMBEDDING_PROVIDER=api`，填写 `EMBED_BASE_URL`、`EMBED_API_KEY`、`EMBED_MODEL_NAME`。 |
| 阿里云重排 | 设置 `SC_RAG_RERANK_PROVIDER=dashscope`，填写 `RERANK_BASE_URL` 和 `RERANK_API_KEY`，默认模型为 `qwen3-rerank`。 |
| Langfuse | 设置 `SC_RAG_LANGFUSE_ENABLED=true`，填写项目地址和公私钥。记录提示词及证据正文需另开 `SC_RAG_LANGFUSE_CAPTURE_CONTENT`。 |

请勿提交 `.env`。本项目面向本机单用户，使用云端模型或开启完整追踪时，问题及论文片段可能发送至对应服务。

### 3. 启动并验证

单独使用 [docker-compose.managed.yml](docker-compose.managed.yml)，它会为容器开启受管模式并设置内部服务地址。

```bash
docker compose -f docker-compose.managed.yml config --quiet
docker compose -f docker-compose.managed.yml up -d --build
docker compose -f docker-compose.managed.yml ps
```

1. 打开 [Streamlit 工作台](http://127.0.0.1:8501)，展开侧栏的「文档管理」，选择 `pymupdf`，上传一篇可复制文字的 PDF。
2. 点击「刷新文档状态」，等到 `ready`。可通过 [问答就绪检查](http://127.0.0.1:8000/ready) 查看检索器与模型配置，或打开 [API 文档](http://127.0.0.1:8000/docs)。
3. 用论文中的术语试问“有多少篇论文提到了 X？”和“论文 Y 如何使用 X？” 核对前者的统计范围和后者引用的原文。

```bash
# 排查启动或入库问题
docker compose -f docker-compose.managed.yml logs --tail=80 api ingest-worker answer-worker

# 停止服务并保留数据
docker compose -f docker-compose.managed.yml stop
```

本地文件与 SQLite 数据保存在 `artifacts/managed/`，Redis 和 Qdrant 使用 Docker 卷。迁移时需要同时备份文件、数据库和对应的向量集合。详见[本机运行、迁移与回滚](docs/backend-operations.md)。

<a id="development-checks"></a>

## 开发与测试

使用 Python 3.11+，在项目根目录执行以下命令。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,ui,qdrant,mcp,docreader,observability]'
make test-all
```

真实服务集成测试需要独立的 `SC_RAG_TEST_REDIS_URL` 和 `SC_RAG_TEST_QDRANT_URL`。未配置时相应测试会跳过。请使用可清空的测试实例。

**延伸阅读**　[源码与架构图](docs/architecture.md) · [证据补检](docs/feedback.md) · [提示词管理](docs/prompt-settings.md) · [MCP 接入](docs/mcp-server.md) · [早期命令行与演示说明](https://github.com/FlyDaphnis/PaperRAG/blob/b9bb4ced967cba48b90436fb8a39a7d490b9bb82/README.md)

项目基于 [SC-RAG-Agent](https://github.com/sylviaedward/SC-RAG-Agent/tree/d2937c44329535708354353e1dda8e17ba070980) 开发，代码包沿用 `sc_rag` 命名。相关组件的版权与许可见 [WeKnora MIT 声明](licenses/WeKnora-MIT.txt)。
