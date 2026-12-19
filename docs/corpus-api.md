# Full-text corpus API

`GET /corpus/fulltext?term=keyword&limit=50&offset=0` selects the active index.
Save its `index_version_id` and `search_token`; pass both on every subsequent page and export. Repeated
`paper_ids` parameters optionally restrict papers. Limit is 1–200. Nonzero
offsets without a version or token return 422. Export without a token also returns 422. Missing versions return 404, expired
versions 410, and an unpublished corpus 409. Restart a search after expiration.

`GET /corpus/fulltext/export?term=keyword&index_version_id=VERSION&search_token=TOKEN` returns
JSON containing `markdown`, `all_pages_fetched: true`, `complete`, and `index_version_id`. It reads
all result pages, without a UI cap, under the corpus publication lock. Explicitly
capped results or broken cursors fail rather than being labelled complete.
Markdown groups readable snippets by paper and PDF page, with occurrence counts, extraction coverage, and coverage error codes. Internal source paths are not exported.

Tool integration contract: `search_fulltext` returns a dictionary with
`matches` (paper_id, alias, title, page, start, end, text, match_start, match_end), `occurrence_total`, `document_total`,
coverage metadata/notices, and `next_offset` (integer or null). `has_more` or
`truncated` must flag any capped terminal page. `complete` describes extraction coverage, independently of pagination. The export preserves that distinction and the UI labels incomplete coverage. Counts and coverage describe
extractable PDF text (including references) from papers in the pinned corpus snapshot, excluding unrecognized image/OCR text. Current deleted
paper IDs are excluded on every request, even for older pinned indexes; thus
a deletion invalidates the token. Pagination and export return 409 with a restart-search notice instead of silently applying an old offset to changed visibility.

The API validates database snapshot paths under the managed indexes directory
and holds the publication lock across construction and reads to protect against snapshot cleanup. Snapshot and deletion metadata are read through a short database connection, closed before PDF scanning; answer-message writes remain unblocked. CorpusTools must also validate derived source paths. No binary PDF endpoint is exposed.

Chat and history tool_result payloads can be downloaded as JSON without duplicating evidence in the answer. PDF page numbers are 1-based; character offsets are 0-based.

`search_token` is a canonical SHA256 fingerprint of the pinned version, tool-normalized literal term, sorted unique paper IDs (null means all), and sorted current deleted-paper exclusions. It is not an authentication secret. Paper filters are sorted before searching so equivalent filter order has identical pagination. Each request recomputes the fingerprint; any supplied mismatched token yields 409. Restart at offset zero without a token to accept the changed scope. Page size is not bound to the token.

Every API operation sets a single absolute monotonic deadline of 60 seconds, shared by all export pages. CorpusTools checks it cooperatively; this is not a hard interruption of an individual extraction call or lock acquisition. Deadline-limited results retain incomplete coverage labels.

## 网页问答中的全文统计

在受管网页的 `auto` 模式中，可以问“有多少篇论文提到了 OpenPCDet，并返回所有命中内容和来源”。明确的关键词问题由规则提取原词。包含统计、逐篇分析等意图但规则无法判定的问题，由模型输出结构化意图。模型提取的关键词必须在问题中出现。探索类问题会进入多轮只读工具调用，普通问题继续走已有问答流程。网页和 MCP 共用 Python 工具，网页无需额外运行 MCP 进程。

- 全文匹配扫描本次运行固定的语料版本。计数取自程序，包含参考文献、网址和页内断行连字符。单轮 50 条，最多 12 次工具调用，总探索时间预算 120 秒。取回条数与扫描总数不同、扫描出错或分页未完成时，页面标明不完整。可用独立的“全文关键词检索”生成 Markdown 全量导出。
- 片段类别按局部排版特征初判，可能误分。仅有参考文献命中时，程序尝试定位同篇正文中的数字方括号引用，包括组合引用。没有穷举作者年份制、上标和所有编号范围。补读原文与匹配记录分开保存。
- 对完整扫描，模型可从候选页中选择补读位置。补读最多 6 页，优先查看编号引用。摘要最多选取前 24 篇的 36,000 字符片段，每篇最多 10 条，使用网页设置的通用助手说明和固定的证据协议。模型返回论文与证据编号，程序校验编号归属并取回原文。未通过校验的摘要可单独重试一次。引用存在性校验不保证所有归纳都准确。
- 下载区和历史会话使用已保存的运行结果，无需再次调用模型。JSON 的 `matches` 是原文命中，`related` 是补读，`summaries` 是模型归纳。`complete` 表示全文扫描和分页均完整，`summary_status` 单独表示模型总结状态。模型不可用时保留确定性统计和原文。按配置使用云模型时，摘要与规划会向该模型发送所需的问题和证据片段。
