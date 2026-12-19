"""Minimal managed workspace and resumable run state."""

import json
import urllib.error
import urllib.request
from contextlib import closing
from uuid import uuid4
from sc_rag.durable_events import stream_run

if __package__:
    from .presentation import answer_markdown, trace_lines
else:
    from presentation import answer_markdown, trace_lines


def managed_enabled(environment):
    return environment.get("SC_RAG_MANAGED", "false").lower() == "true"


def apply_event(state, sequence, kind, data):
    if sequence <= state.get("cursor", 0):
        return False
    state["cursor"] = sequence
    if kind == "step":
        state.setdefault("steps", []).append(data)
        if data.get("action") == "reset_draft":
            state.pop("draft", None)
    elif kind == "delta":
        if "result" not in state:
            state["draft"] = state.get("draft", "") + data.get("text", "")
    elif kind == "warning":
        state.setdefault("warnings", []).append(data)
    elif kind == "result":
        state["result"] = data
        state.pop("draft", None)
        state.pop("error", None)
    elif kind == "error":
        state["error"] = data.get("message", "运行未完成")
    return True


def restore_run(request, run_id):
    run = request("GET", f"/runs/{run_id}")
    state = {
        "run_id": run_id,
        "session_id": run["session_id"],
        "cursor": 0,
        "steps": [],
    }
    if run["status"] == "succeeded":
        state["result"] = run["result"]
    elif run["status"] in ("failed", "interrupted", "cancelled"):
        state["error"] = run.get("error") or "运行未完成"
        state["needs_replay"] = True
    return state


class Client:
    def __init__(self, api_url):
        self.api_url = api_url

    def request(self, method, path, payload=None, headers=None, body=None):
        request_headers = dict(headers or {})
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            request_headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self.api_url + path, data=body, headers=request_headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            try:
                detail = json.load(error).get("detail", str(error))
            except (ValueError, OSError):
                detail = str(error)
            raise RuntimeError(f"请求失败（{error.code}）：{detail}") from error
        except (urllib.error.URLError, OSError) as error:
            raise RuntimeError(f"请求失败：{error}") from error

    def upload(self, uploaded, parser):
        boundary = uuid4().hex
        filename = uploaded.name.replace('"', "").replace("\r", "").replace("\n", "").replace("\\", "_")
        body = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="parser"\r\n\r\n{parser}\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\nContent-Type: application/pdf\r\n\r\n'
        ).encode()
        body += uploaded.getvalue() + f"\r\n--{boundary}--\r\n".encode()
        return self.request(
            "POST",
            "/documents",
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            body=body,
        )


def render_managed(st, api_url, render_citations, render_agent_trace):
    client = Client(api_url)
    try:
        _render_workspace(st, client, render_citations, render_agent_trace)
    except (RuntimeError, ValueError, KeyError) as error:
        st.error(str(error))


def _render_workspace(st, client, render_citations, render_agent_trace):
    if st.sidebar.button("提示词设置"):
        st.query_params["view"] = "prompts"
        st.rerun()
    if st.query_params.get("view") == "prompts":
        render_prompt_settings(st, client)
        return
    st.markdown(
        """<style>
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        flex-direction: row-reverse; margin-left: auto; width: fit-content;
        max-width: 85%; background: #d9f7be;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
        margin-right: auto; max-width: 92%; background: #f6f7f9;
    }
    </style>""",
        unsafe_allow_html=True,
    )
    with st.sidebar:
        with st.expander("文档管理", expanded=False):
            parser = st.selectbox("文档解析器", ["pymupdf", "weknora"])
            uploaded = st.file_uploader("上传 PDF", type=["pdf"])
            if st.button("上传", disabled=uploaded is None):
                client.upload(uploaded, parser)
                st.success("已提交处理；刷新可查看状态。")
            st.button("刷新文档状态")
            visible_documents = [
                doc
                for doc in client.request("GET", "/documents")
                if not doc.get("deleted_at") and doc.get("status") not in ("deleted", "deleting")
            ]
            if not visible_documents:
                st.caption("暂无论文，请上传 PDF。")
            for document in visible_documents:
                with st.expander(document.get("filename") or document["id"]):
                    st.write(document.get("status", ""))
                    document_jobs = document.get("jobs") or []
                    if document_jobs:
                        latest_job = document_jobs[-1]
                        st.caption(
                            f"任务：{latest_job.get('status', '')} · "
                            f"派发：{latest_job.get('dispatch_state', '')}"
                        )
                        if latest_job.get("error"):
                            st.error(latest_job["error"])
                    if st.button("重建索引", key=f"rebuild-{document['id']}"):
                        client.request(
                            "POST",
                            f"/documents/{document['id']}/rebuild",
                            {"parser": parser},
                        )
                        st.rerun()
                    if st.button("删除文档", key=f"delete-document-{document['id']}"):
                        client.request("DELETE", f"/documents/{document['id']}")
                        st.rerun()
        with st.expander("会话历史", expanded=False):
            if st.button("新会话"):
                session = client.request("POST", "/sessions", {"title": "新会话"})
                st.query_params["session_id"] = session["id"]
                st.query_params.pop("run_id", None)
                st.rerun()
            sessions = client.request("GET", "/sessions")
            if not sessions:
                st.caption("暂无会话历史。")
            for session in sessions:
                if st.button(session["title"], key=f"session-{session['id']}"):
                    st.query_params["session_id"] = session["id"]
                    st.query_params.pop("run_id", None)
                    st.rerun()
            session_id = st.query_params.get("session_id")
            if session_id:
                if st.button("删除当前会话"):
                    client.request("DELETE", f"/sessions/{session_id}")
                    st.query_params.pop("session_id", None)
                    st.query_params.pop("run_id", None)
                    st.rerun()

    render_fulltext(st, client)
    run_id = st.query_params.get("run_id")
    state = None
    if run_id:
        state_key = f"managed-run-{run_id}"
        if state_key not in st.session_state:
            st.session_state[state_key] = restore_run(client.request, run_id)
        state = st.session_state[state_key]
        st.query_params["session_id"] = state["session_id"]
    session_id = st.query_params.get("session_id")
    rendered_run = False
    if session_id:
        messages = client.request("GET", f"/sessions/{session_id}/messages")
        if not run_id:
            answered_runs = {message.get("run_id") for message in messages if message["role"] == "assistant"}
            pending = next(
                (
                    message.get("run_id")
                    for message in reversed(messages)
                    if message["role"] == "user"
                    and message.get("run_id")
                    and message["run_id"] not in answered_runs
                ),
                None,
            )
            if pending:
                st.query_params["run_id"] = pending
                st.rerun()
        for message in messages:
            if state and message["role"] == "assistant" and message.get("run_id") == run_id:
                continue
            with st.chat_message(message["role"]):
                if message["role"] == "assistant":
                    st.markdown(answer_markdown(message["content"]))
                    payload = message.get("payload") or {}
                    render_agent_trace(payload.get("agent_trace"))
                    render_tool_export(
                        st, payload, "history-" + str(message.get("id", message.get("run_id")))
                    )
                    if "kind_counts" not in (payload.get("tool_result") or {}):
                        with st.expander("查看引用证据", expanded=False):
                            render_citations(payload.get("claims", []))
                else:
                    st.write(message["content"])
                if message.get("deleted_source_paper_ids"):
                    st.caption("部分来源已删除，历史回答仍保留。")
            if state and message["role"] == "user" and message.get("run_id") == run_id:
                with st.chat_message("assistant"):
                    _render_run(st, client, run_id, state, render_citations, render_agent_trace)
                rendered_run = True
        if state and not rendered_run:
            with st.chat_message("assistant"):
                _render_run(st, client, run_id, state, render_citations, render_agent_trace)
    mode = st.sidebar.selectbox(
        "回答模式", ["auto", "fundamentals", "paper_lookup", "comparison", "deep_search"]
    )
    st.sidebar.caption("自动模式支持全文统计和多步检索。试试「有多少篇论文提到了 OpenPCDet？」")
    question = st.chat_input(
        "输入问题，回车发送",
        key="managed-question",
        disabled=bool(state and "result" not in state and "error" not in state),
    )
    submitted = bool(question)
    if submitted and question.strip():
        if not session_id:
            session = client.request("POST", "/sessions", {"title": question[:80]})
            session_id = session["id"]
            st.query_params["session_id"] = session_id
        submission = (session_id, question, mode)
        pending = st.session_state.get("managed-submission")
        if not pending or pending["input"] != submission:
            pending = {"input": submission, "key": str(uuid4())}
            st.session_state["managed-submission"] = pending
        run = client.request(
            "POST",
            f"/sessions/{session_id}/runs",
            {"question": question, "mode": mode},
            headers={"Idempotency-Key": pending["key"]},
        )
        st.query_params["run_id"] = run["id"]
        st.session_state.pop("managed-submission", None)
        st.rerun()


def _render_run(st, client, run_id, state, render_citations, render_agent_trace):
    trace = st.empty()
    answer_view = st.empty()
    warning_view = st.empty()

    def render_live():
        answer_view.empty()
        with answer_view.container():
            if "result" not in state and state.get("draft"):
                st.warning("未验证草稿：内容尚未通过证据校验，请勿作为最终回答。")
                st.markdown(answer_markdown(state["draft"]))
        with warning_view.container():
            for warning in state.get("warnings", []):
                st.warning(warning.get("message") or warning.get("text") or "草稿已截断。")

    render_live()
    if state.get("needs_replay") or ("result" not in state and "error" not in state):
        with st.spinner("正在恢复运行并等待结果…"):
            with closing(stream_run(client.api_url, run_id, after=state["cursor"])) as frames:
                for sequence, kind, data in frames:
                    if apply_event(state, sequence, kind, data):
                        render_live()
                        if kind == "step":
                            trace.code(trace_lines(state["steps"]), language=None, wrap_lines=True)
        state.pop("needs_replay", None)
    if state.get("error"):
        st.error(state["error"])
    if state.get("result"):
        result = state["result"]
        if result.get("agent_trace"):
            trace.empty()
        answer_view.markdown(answer_markdown(result.get("answer", "")))
        render_agent_trace(result.get("agent_trace"))
        render_tool_export(st, result, "run-" + run_id)
        if "kind_counts" not in (result.get("tool_result") or {}):
            with st.expander("查看引用证据", expanded=False):
                render_citations(result.get("claims", []))


def render_prompt_settings(st, client):
    st.subheader("提示词设置")
    if st.button("返回聊天"):
        st.query_params.pop("view", None)
        st.rerun()
    current = client.request("GET", "/prompt-settings")
    st.caption(f"当前生效版本：{current['version']} · 更新时间：{current['created_at']}")
    st.info("保存后用于所有会话的新提问；排队和执行中的任务保持原版本。修改提示词不会增加全库统计等能力。")
    st.caption(current["protocol"])
    labels = current["labels"]

    def load(config, version):
        st.session_state["prompt_base_version"] = version
        st.session_state["prompt_draft"] = dict(config)
        for name, value in config.items():
            st.session_state["prompt_field_" + name] = value

    if "prompt_base_version" not in st.session_state:
        load(current["config"], current["version"])
    for name in labels:
        if "prompt_field_" + name not in st.session_state:
            st.session_state["prompt_field_" + name] = st.session_state.get(
                "prompt_draft", current["config"]
            )[name]
    if st.session_state["prompt_base_version"] != current["version"]:
        st.warning("配置已更新。请先放弃修改以加载当前版本，再编辑保存；当前草稿尚未覆盖。")
    if st.button("放弃修改"):
        load(current["config"], current["version"])
    if st.button("恢复默认"):
        load(current["defaults"], current["version"])
    if st.button("加载通用论文研究助手预设"):
        load(current["generic_preset"], current["version"])
    versions = client.request("GET", "/prompt-settings/versions")
    chosen = st.selectbox("历史版本", [item["version"] for item in versions])
    if st.button("加载历史版本到表单"):
        load(next(item["config"] for item in versions if item["version"] == chosen), current["version"])
    st.caption(
        "默认值、预设和历史版本均仅加载到表单，点击保存才会生效。每字段最多 8000 字符，总计最多 30000 字符。"
    )

    def remember_draft():
        st.session_state["prompt_draft"] = {name: st.session_state["prompt_field_" + name] for name in labels}

    config = {
        name: st.text_area(
            label, key="prompt_field_" + name, height=140, max_chars=8000, on_change=remember_draft
        )
        for name, label in labels.items()
    }
    remember_draft()
    submitted = st.button("保存并生效")
    if submitted:
        saved = client.request(
            "PUT",
            "/prompt-settings",
            {"base_version": st.session_state["prompt_base_version"], "config": config},
        )
        st.session_state["prompt_base_version"] = saved["version"]
        st.session_state["prompt_saved_notice"] = f"已保存版本 {saved['version']}，后续新提问立即生效。"
        st.rerun()
    if notice := st.session_state.pop("prompt_saved_notice", None):
        st.success(notice)


def render_fulltext(st, client):
    from urllib.parse import urlencode

    with st.expander("全文关键词检索", expanded=False):
        term = st.text_input("全文关键词", key="fulltext-term")
        if st.button("检索全文", disabled=not term.strip()):
            st.session_state["fulltext-result"] = client.request(
                "GET", "/corpus/fulltext?" + urlencode({"term": term})
            )
            st.session_state["fulltext-query"] = term
        result = st.session_state.get("fulltext-result")
        if not result:
            return
        st.caption("当前语料快照所含论文的PDF可提取文本（含参考文献），不含未识别图片/OCR文字")
        st.write(
            f"匹配次数：{result.get('occurrence_total', '未知')} · 文档数：{result.get('document_total', '未知')}"
        )
        for hit in result.get("matches", []):
            st.caption(f"{hit.get('title') or hit.get('paper_id', '')} · PDF 页码 {hit.get('page', '未知')}")
            st.text(hit.get("snippet") or hit.get("text", ""))
        if result.get("incomplete") or result.get("complete") is False:
            st.warning("原文提取覆盖不完整；结果不代表所有 PDF。")
        st.json({key: value for key, value in result.items() if key != "matches"})
        query = {
            "term": st.session_state["fulltext-query"],
            "index_version_id": result["index_version_id"],
            "search_token": result["search_token"],
        }
        try:
            if result.get("next_offset") is not None and st.button("下一页全文结果"):
                st.session_state["fulltext-result"] = client.request(
                    "GET", "/corpus/fulltext?" + urlencode({**query, "offset": result["next_offset"]})
                )
                st.rerun()
            if st.button("生成完整检索 Markdown"):
                exported = client.request("GET", "/corpus/fulltext/export?" + urlencode(query))
                if exported.get("all_pages_fetched"):
                    label = (
                        "下载完整检索 Markdown"
                        if exported.get("complete")
                        else "下载检索 Markdown（覆盖不完整）"
                    )
                    st.download_button(label, exported["markdown"], "fulltext.md", "text/markdown")
        except RuntimeError as error:
            if "409" not in str(error) and "410" not in str(error):
                raise
            st.session_state.pop("fulltext-result", None)
            st.warning("检索范围或查询已变化，请点击“检索全文”重新开始。")


def render_tool_export(st, result, key):
    tool_result = result.get("tool_result")
    if not tool_result:
        return
    complete = tool_result.get("complete") is True
    if "kind_counts" in tool_result:
        render_corpus_report(st, result, key)
    label = "下载检索结果" if complete else "下载检索结果（请核对覆盖范围）"
    st.download_button(
        label,
        json.dumps(tool_result, ensure_ascii=False, indent=2),
        "corpus-results.json",
        "application/json",
        key="tool-export-" + key,
    )


SOURCE_LABELS = {
    "text": "正文等片段",
    "reference": "参考文献",
    "url": "网址",
    "indirect": "关联引用",
    "context": "补读上下文",
}


def _sources(report):
    groups = {}
    for row in report["matches"]:
        groups.setdefault(row["paper_id"], []).append(row)
    for pid, rows in groups.items():
        related = [r for r in report["related"] if r["paper_id"] == pid]
        yield pid, rows, related


def _source_label(row):
    label = SOURCE_LABELS[row["kind"]]
    return f"{row['evidence_id']} · {label} · PDF p.{row['page']}"


def report_markdown(result):
    """Render only the saved answer snapshot. No re-query on history or download."""
    report = result["tool_result"]
    lines = [
        "# 论文全文检索报告",
        "",
        result["answer"],
        "",
        "## 逐条原文",
        "",
        "补读上下文与关联引用不计入关键词命中次数。",
        "",
    ]
    if not report["complete"]:
        lines.extend(["**本次结果不完整，请核对原文提取和分页状态。**", ""])
    for pid, rows, related in _sources(report):
        title = " ".join((rows[0].get("title") or pid).split())
        lines.extend([f"### {title}（{len(rows)} 处）", "", pid, ""])
        summary = report["summaries"].get(pid)
        if summary:
            lines.extend(["总结依据 " + summary["evidence_id"], ""])
        for row in rows + related:
            lines.append("#### " + _source_label(row))
            if "match_start" in row:
                lines.append(f"页内字符 {row['match_start']}–{row['match_end']}")
            lines.append("")
            lines.extend("    " + line for line in row["text"].split("\n"))
            lines.append("")
    if report.get("index_version_id"):
        lines.append("索引版本 " + report["index_version_id"])
    return "\n".join(lines) + "\n"


def render_corpus_report(st, result, key):
    report = result["tool_result"]
    coverage = report.get("coverage") or {}
    if coverage:
        st.caption(
            f"可完整读取 {coverage['documents_complete']} / {coverage['document_total']} 篇"
            " · 含参考文献 · 页码按 PDF 阅读器顺序"
        )
    if not report["complete"]:
        st.warning("扫描或分页未完成，下载文件只包含本次取回的结果。")
    if report["matches"]:
        with st.expander(f"查看命中原文和补读依据（{len(report['matches'])} 处命中）"):
            for pid, rows, related in _sources(report):
                title = rows[0].get("title") or pid
                with st.expander(f"{title} · {len(rows)} 处"):
                    summary = report["summaries"].get(pid)
                    if summary:
                        st.caption("总结依据 " + summary["evidence_id"])
                    for row in rows + related:
                        st.caption(_source_label(row))
                        st.text(row["text"])
    label = "下载全文检索报告（Markdown）" if report["complete"] else "下载已返回部分（Markdown）"
    st.download_button(
        label, report_markdown(result), "paper-rag-report.md", "text/markdown", key="report-" + key
    )
