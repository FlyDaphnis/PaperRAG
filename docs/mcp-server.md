# 用 MCP 访问本机论文库

本地 MCP 客户端通过 stdio 启动 `sc-rag-mcp`，断开后子进程退出。无需额外端口、FastAPI 或 RQ Worker。服务读取网页使用的受管论文库，只开放三个查询工具。上传、删除、重建和提示词编辑仍由原应用负责。首次读取可能写入 PDF 页文本缓存。

## 安装与连接

在已初始化受管论文库的项目目录中安装可选依赖。使用现有虚拟环境即可。

```bash
.venv/bin/python -m pip install -e '.[mcp]'
.venv/bin/sc-rag-mcp --help
```

支持 `mcpServers` 的客户端可以合并下面的配置。将两处 `/absolute/path/to/project` 换成同一个项目的绝对路径。不要覆盖其他服务器配置。若客户端使用其他格式，选择 stdio 并分别填入命令和参数。

```json
{
  "mcpServers": {
    "paper-rag": {
      "command": "/absolute/path/to/project/.venv/bin/sc-rag-mcp",
      "args": ["--env-file", "/absolute/path/to/project/.env"]
    }
  }
}
```

服务按 `.env` 所在目录解析相对路径。进程环境变量优先，密钥保留在原配置中。修改配置后重新连接。直接在终端启动服务会等待 MCP 消息。

## 如何选工具

| 工具 | 示例输入 | 使用场景 |
| --- | --- | --- |
| `search_papers` | `{"query":"激光雷达安全测试","limit":5}` | 按相关性查找论文，每篇返回一个预览。最多返回 20 篇，不能由排名推断全库数量。 |
| `search_fulltext` | `{"term":"OpenPCDet","limit":20}` | 在 PDF 文本中统计包含关键词的论文数和出现次数，包含参考文献。忽略大小写，处理页内跨行连字符。可传 `paper_ids` 限定范围。每页最多 100 条。 |
| `read_passages` | `{"paper_id":"论文标识","page":1,"index_version_id":"检索返回的版本"}` | 核对 PDF 原文。页码从 1 开始，字符位置从 0 开始。单次最多 8000 字符，若有 `next_start` 则作为下次的 `start`。 |

例如，要找出所有提及 OpenPCDet 的论文并区分正文与参考文献，可让客户端按以下步骤调用工具。

1. 直接用 `search_fulltext` 查全库，读取 `document_total` 和 `occurrence_total`。这两个数是本次扫描的总数，翻页时不要累加。
2. 若 `next_offset` 非空，保持关键词和论文筛选范围不变，将它作为 `offset`，同时传回 `index_version_id` 和 `search_token`。遇到版本或可见性变化时丢弃旧分页结果，从第一页重查。
3. 查看 `complete` 和 `errors`。若有扫描页、原文缺失或超时，只能报告已确认的命中。`pagination_complete` 仅表示已取完本次扫描返回的命中。
4. 用命中的 `paper_id`、`page` 和 `index_version_id` 调用 `read_passages`，核对上下文，按论文和 PDF 页码引用。仅出现在参考文献中不足以证明实验使用了该工具。

## 数据与依赖

- `search_papers` 使用项目配置的检索链路。启用了 Qdrant 时需要相应服务可用，云端向量化和重排可能发送查询及候选片段并产生费用。使用本地嵌入模型时另装 `hybrid` 依赖。
- 全文匹配和按页读取在本地完成。三个工具均不调用项目的聊天模型。客户端可能把工具结果发送给它使用的模型，只连接可信客户端。论文文本仅作为证据使用。
- 如果提示找不到受管库，检查 `--env-file` 和 `SC_RAG_DATA_DIR`。如果尚未发布索引，先在原应用中完成论文入库。已发布的空索引会返回零命中。
- 可用 `.venv/bin/python -m pytest -q tests/test_mcp_server.py` 验证协议握手、工具调用、分页与删除可见性。测试使用临时论文库。
