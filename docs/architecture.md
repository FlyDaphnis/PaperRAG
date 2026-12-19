# PaperRAG 架构与源码阅读指南

**第一次读代码，打开 [GroundedAnswerService.answer](../src/sc_rag/answering.py)，先只看这一个方法。** 它决定问题会交给哪个模块。想看一篇论文为什么没被统计进去，跟进全文工具。想看某句话为什么没被引用，跟进问答模块。

![受管问答、文档入库与 MCP 访问路径](architecture.svg)

图中每一行独立阅读。网页提交问答后接第二行，上传或重建文档后接第三行。第四行是 Codex 等外部客户端直接读取论文的入口。

## 1. 用三个问题读懂路由

| 试问 | 先看哪里 | 核验什么 |
| --- | --- | --- |
| “这篇论文的表 3 采用了什么指标？” | [qa/source_scope.py](../src/sc_rag/qa/source_scope.py) → [qa/retrieval.py](../src/sc_rag/qa/retrieval.py) | 能否唯一定位论文和表格，是否读到了指定区域 |
| “有多少篇论文提到了 OpenPCDet？” | [agent/routing.py](../src/sc_rag/agent/routing.py) → [agent/fulltext.py](../src/sc_rag/agent/fulltext.py) | 覆盖了多少论文、匹配了多少次、是否读完所有分页 |
| “对比不同论文怎么用 OpenPCDet，哪些明确使用了它提供的预训练模型？” | 选择深度检索，跟进 [agent/exploration.py](../src/sc_rag/agent/exploration.py) → [agent/executor.py](../src/sc_rag/agent/executor.py) | 有没有读到方法和实验正文，能否区分框架、权重来源与仅列参考文献 |

[services/runtime.py](../src/sc_rag/services/runtime.py) 在有受管索引版本时给问答服务装配 `CorpusTools`。入口先尝试解析指定来源和范围。限定页码、表格或章节的请求优先按范围读取。没有锁定范围时，明确的字面统计可以按规则直接分流。自动模式下，带有全库意图但规则无法确定的问题才交给模型分类。分类失败会记录 `fallback=qa`。

### 普通问答

1. [qa/context.py](../src/sc_rag/qa/context.py) 建立本次请求的 `AnswerRun`，保存模式、历史、提示词、范围和事件回调。
2. [qa/retrieval.py](../src/sc_rag/qa/retrieval.py) 读取指定区域或调用检索器。在配置了混合索引时，[HybridRetriever.search](../src/sc_rag/retrieval/hybrid.py) 并行发起 BM25 和向量召回，依次执行 RRF、去重、可选重排、MMR、单篇限额和父块回捞。独立的 `/search` 和综述仍从 [request_index](../src/sc_rag/api/__init__.py) 获取 BM25。
3. [qa/evidence.py](../src/sc_rag/qa/evidence.py) 和 [retrieval/context.py](../src/sc_rag/retrieval/context.py) 合并相邻片段、过滤冗余、分配上下文预算。默认最多 10 块、共 14,000 字符。对照 `EvidencePlan` 确认原文是否真正进入了提示词。
4. [agent/grounding.py](../src/sc_rag/agent/grounding.py) 在具备语料工具和父块等条件时启用补检。`prepare()` 检查证据缺口，[recovery.py](../src/sc_rag/agent/recovery.py) 在目标论文内补查，[references.py](../src/sc_rag/agent/references.py) 处理正文编号与书目关联。首轮草稿仍有缺项时，`retry()` 最多触发一轮补证后重新生成。
5. [qa/generation.py](../src/sc_rag/qa/generation.py) 按本轮证据重新建立片段编号，调用 [chat_client.py](../src/sc_rag/chat_client.py)。[qa/validation.py](../src/sc_rag/qa/validation.py) 定义输出契约，[qa/finalize.py](../src/sc_rag/qa/finalize.py) 绑定引用并检查回答。一次格式修复和一次补证重答解决的是两个不同的问题。

**引用通过校验，仍需检查结论。** 例如文献表出现某工具名，可以支持“提到了该工具”。要判断是否使用了该工具分发的权重，还需要核对实验正文中对模型来源的描述。

### 全文统计

[tools/corpus.py](../src/sc_rag/tools/corpus.py) 中的 `search_fulltext` 逐页处理可见文档。它忽略大小写、压缩空白、处理页内换行连字符，并把匹配位置映射回原文。每篇论文可有多处命中。跨页断开的词、未提取的图片文字不在这一匹配能力内。

[agent/fulltext.py](../src/sc_rag/agent/fulltext.py) 按 `next_offset` 逐页收集。诊断时先看 `extraction_complete`，再看 `pagination_complete`，最后核对 `document_total`、`occurrence_total` 和实际返回的记录。数量不符会标记 `count_mismatch`。只有扫描、分页和核数都完成，才能把结果当作完整清单。需要归纳时由 [tools/report.py](../src/sc_rag/tools/report.py) 组织报告。

### 深度检索

[tool_agent.py](../src/sc_rag/tool_agent.py) 建立 [ToolRun](../src/sc_rag/agent/state.py)。模型提出工具名和参数，程序按白名单执行，拒绝相同参数的重复调用，把工具结果放回下一轮。三个工具共享 [CorpusTools](../src/sc_rag/tools/corpus.py)。

| 工具 | 适合回答 | 使用边界 |
| --- | --- | --- |
| `search_papers` | 哪些论文值得先看 | 返回相关性排序预览，无法据此推算总篇数 |
| `search_fulltext` | 某个字面词出现在哪里 | 统计字面匹配，包含网址和参考文献 |
| `read_passages` | 指定论文某页的原文怎么写 | 按 PDF 页序和偏移读取，需检查是否完整覆盖目标段落 |

探索上限为 6 轮、12 次工具调用、120 秒。每轮开始时检查序列化对话是否已达 60,000 字符，连续两轮没有新增证据也会停止。该时间预算用于探索阶段，最终生成还有独立耗时。

[Exploration._synthesize](../src/sc_rag/agent/exploration.py) 用 `CollectedRetriever` 包装收集到的片段，以 `fundamentals` 模式复用普通问答。合成服务没有再次装配工具。若轨迹出现 `context_budget`，优先检查 `tool_result.stop_reason`、已读论文和实际保留的片段。探索结果的 `complete` 始终为假，不能拿它承诺全库覆盖。

## 2. 从网页追到后台，再从断点恢复

```mermaid
sequenceDiagram
    participant UI as Streamlit
    participant API as FastAPI
    participant DB as SQLite
    participant Q as Redis + RQ
    participant W as Answer Worker
    UI->>API: POST /sessions/{session_id}/runs
    API->>DB: 保存问题、快照和待投递任务
    API->>Q: 尝试投递，失败由调度器补投
    API-->>UI: 202 和 run_id
    Q->>W: 领取 job_id
    UI->>API: GET /runs/{run_id}/events
    loop 阶段事件或草稿
        W->>DB: 按 run_id 追加序号和内容
        W-->>Q: 唤醒订阅者
        API->>DB: 读取游标之后的事件
        API-->>UI: SSE id 与事件
    end
    W->>DB: 同一事务提交成功消息、终态及结果事件
    UI->>API: 断线后携带 Last-Event-ID 重订阅
    API->>DB: 读取未接收事件
    API-->>UI: 补发至 result 或 error
```

- **提交**　[ui/managed.py](../ui/managed.py) → [api/sessions.py](../src/sc_rag/api/sessions.py) → [services/sessions.py](../src/sc_rag/services/sessions.py) → [repositories/runs.py](../src/sc_rag/repositories/runs.py)。创建时固定历史、提示词、索引版本与排除列表。同一会话内，幂等键与输入一致时复用已有运行。
- **执行**　[workers/dispatch.py](../src/sc_rag/workers/dispatch.py) 负责投递和状态核对，[workers/execution.py](../src/sc_rag/workers/execution.py) 领取任务、维持租约、执行问答或入库。[repositories/jobs.py](../src/sc_rag/repositories/jobs.py) 控制任务状态更新。
- **恢复**　[durable_events.py](../src/sc_rag/durable_events.py) 从 SQLite 读取事件，Redis 用于通知。重连携带 `Last-Event-ID` 或 `after`，客户端按序号去重。`delta` 是草稿，`result` 是最终结果。网络中断可以补发事件，Worker 已中断的模型请求需要重新发起。
- **兼容入口**　[api/chat.py](../src/sc_rag/api/chat.py) 的 `/answer` 和 `/answer/stream` 在受管模式下共用后台运行。独立模式直接在进程内执行，缺少持久化重放。

## 3. 上传后，论文什么时候可以检索

1. [api/documents.py](../src/sc_rag/api/documents.py) 调用 [DocumentService](../src/sc_rag/services/documents.py) 校验上传、识别重复并登记任务。文档处理走 `ingest` 队列。
2. Worker 按任务快照调用 [parsers.py](../src/sc_rag/ingestion/parsers.py)，通过 [structure.py](../src/sc_rag/ingestion/structure.py) 识别结构、表格与参考文献。[parent_child.py](../src/sc_rag/ingestion/parent_child.py) 生成带物理页码映射的父子块。子块参与向量索引，父块用于补上下文。
3. [indexing.py](../src/sc_rag/ingestion/indexing.py) 处理向量复用与集合构建。[publication.py](../src/sc_rag/ingestion/publication.py) 准备并校验快照，提交时切换活动版本。新请求从同一版分块载入 BM25 和对应的 Qdrant 集合。删除标记会影响新请求的可见范围，已有运行继续使用提交时的范围。

## 4. 网页与 Codex 如何共享工具

网页在 Python 进程内调用工具。Codex 通过 stdio 连接 [mcp_server.py](../src/sc_rag/mcp_server.py)，由客户端选择工具和组织回答。MCP 和 HTTP 全文接口共用 [tools/access.py](../src/sc_rag/tools/access.py) 的索引版本、可见性与分页校验。MCP 读取无需经过问答队列，相关性检索仍可能调用配置的向量和重排 API。详见 [MCP 接入说明](mcp-server.md)。

## 5. 改哪里，测什么

| 想检查的问题 | 优先看 | 对应测试 |
| --- | --- | --- |
| 网页修改提示词后何时生效 | [提示词版本](../src/sc_rag/prompt_settings.py)、[默认模板](../src/sc_rag/qa/prompts.py)、[请求快照](../src/sc_rag/qa/context.py) | [test_prompt_settings.py](../tests/test_prompt_settings.py) |
| 指定论文、表格、页码定位偏差 | [范围识别](../src/sc_rag/qa/source_scope.py)、[表格边界](../src/sc_rag/ingestion/table_regions.py) | [test_source_scope.py](../tests/test_source_scope.py)、[test_structure_v3.py](../tests/test_structure_v3.py) |
| 证据遗漏或补查无效 | [候选与预算](../src/sc_rag/qa/evidence.py)、[证据补检](../src/sc_rag/agent/grounding.py) | [test_grounding_loop.py](../tests/test_grounding_loop.py) |
| 工具选择错误、过早停止 | [路由](../src/sc_rag/agent/routing.py)、[探索](../src/sc_rag/agent/exploration.py) | [test_tool_routing.py](../tests/test_tool_routing.py)、[test_agent_limits.py](../tests/test_agent_limits.py) |
| 引用样式、草稿、轨迹展示 | [展示格式](../ui/presentation.py)、[会话页面](../ui/managed.py) | [test_managed_ui.py](../tests/test_managed_ui.py) |
| 队列、消息和断线恢复 | [事件流](../src/sc_rag/durable_events.py)、[运行记录](../src/sc_rag/repositories/runs.py) | [test_durable_events.py](../tests/test_durable_events.py)、[test_managed_integration.py](../tests/test_managed_integration.py) |

### 开发约定

- 新代码直接从所属包导入。例如 `sc_rag.qa.evidence`、`sc_rag.tools.corpus`、`sc_rag.retrieval.hybrid`。旧路径集中在 [_compat/](../src/sc_rag/_compat/)，[包入口](../src/sc_rag/__init__.py) 在找不到同名正式模块时才从这里加载。部分编辑器无法静态跟踪旧路径，查实现时请打开新模块。
- 保持 [tasks.py](../src/sc_rag/tasks.py) 的 RQ 调用路径和 [persistence.py](../src/sc_rag/persistence.py) 的数据库导出稳定。不要把业务逻辑写进兼容层。
- [Alembic 迁移](../src/sc_rag/repositories/migrations/) 随数据库模块打包，路径为 `sc_rag.repositories:migrations`。[安装包测试](../tests/test_installed_package.py) 会在隔离目录验证旧导入、队列入口和重复初始化。
- 安装 [开发依赖](../README.md#development-checks) 后运行 `make format-check` 和 `make test-all`。前者检查后端与 Streamlit 源码，`make format` 执行格式化。真实服务测试需要专用、可清空的 Redis 与 Qdrant。参考 [运行与迁移说明](backend-operations.md)。
