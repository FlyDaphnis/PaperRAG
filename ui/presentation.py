"""Display-only formatting shared by live, replayed and historical answers."""

import re

_CITATION = re.compile(
    r"(?<!\\)\[(?:E\d+\.S\d+|[^\[\]\n]+?, PDF p\.\d+)\](?!\()" r"|（PDF p\.\d+(?:、\d+)*）"
)


def answer_markdown(text):
    def style(match):
        label = re.sub(r"([\\\[\]_*])", r"\\\1", match[0])
        return f":small[:gray[{label}]]"

    return _CITATION.sub(style, text)


_LABELS = {
    "classify_question": "识别问题类型",
    "retrieve_evidence": "检索证据",
    "assess_evidence": "评估证据",
    "recover_missing_facts": "补查缺失事实",
    "validate_grounding": "核验证据支持",
    "generate_or_abstain": "回答或拒答",
    "classify_intent": "识别检索意图",
    "classify": "识别问题类型",
    "plan": "制定计划",
    "resolve_source": "定位论文与范围",
    "retrieve": "检索证据",
    "rerank": "语义重排",
    "query_rewrite": "改写查询",
    "expand_parent_context": "回读父块上下文",
    "evidence_gate": "检查可用证据",
    "decompose": "拆解问题",
    "subtasks": "列出子任务",
    "evidence_evaluate": "评估事实覆盖",
    "reflect": "检查证据缺口",
    "targeted_search": "定向检索",
    "expand_neighbors": "扩展相邻段落",
    "lookup_reference": "回查参考文献",
    "citation_link": "核对正文与书目",
    "supplement_retrieve": "补充检索",
    "source_coverage": "核对来源覆盖",
    "tool_plan": "规划工具调用",
    "search_papers": "搜索相关论文",
    "search_fulltext": "搜索全文",
    "read_passages": "精读原文",
    "check_evidence": "检查证据充分性",
    "stop_exploration": "结束工具探索",
    "count_matches": "统计命中",
    "inspect_sources": "核查来源",
    "summarize": "逐篇总结",
    "repair_summary": "修正总结",
    "generate": "生成回答",
    "repair": "修复回答",
    "validate": "校验引用",
    "relevance_gate": "检查是否切题",
    "narrative_validate": "核对正文引用",
    "reset_draft": "重置草稿",
    "finalize": "整理最终回答",
    "gate": "检查回答条件",
    "started": "开始",
    "running": "执行中",
    "succeeded": "成功",
    "partial": "部分完成",
    "blocked": "未通过",
    "failed": "失败",
    "fallback": "回退",
    "truncated": "已截断",
    "auto": "自动",
    "fundamentals": "基础问答",
    "paper_lookup": "单篇查阅",
    "comparison": "对比分析",
    "deep_search": "深度检索",
    "explore": "工具探索",
    "fulltext": "全文统计",
    "qa": "常规问答",
    "answered": "已回答",
    "abstained": "拒答",
    "answer_completed": "回答已完成",
    "scan_complete": "全文扫描完成",
    "context_budget": "探索上下文已满",
    "call_budget": "已达工具调用上限",
    "round_budget": "已达轮次上限",
    "deadline": "已达时间上限",
    "no_new_evidence": "没有新增证据",
    "new_evidence": "已获得新证据",
    "planning_complete": "规划完成",
    "planning_failed": "规划失败",
    "evidence_sufficient": "证据充分",
    "tool_failed": "工具执行失败",
    "coverage_unconfirmed": "未确认完整覆盖",
    "count_mismatch": "统计结果不一致",
    "unresolved_source": "未定位到论文",
    "ambiguous_source": "来源不唯一",
    "invalid_page_range": "页码范围无效",
    "source_region_not_found": "未找到指定区域",
    "incomplete_region": "指定区域未读全",
    "partial_context": "上下文不完整",
    "missing_scoped_evidence": "指定范围缺少证据",
    "stream_incomplete": "输出流中断",
    "retrieval_returned_no_evidence": "未检索到证据",
    "core_question_not_supported": "证据不足以回答核心问题",
    "model_output_validation_failed_after_repair": "修复后仍未通过校验",
    "explicit_target_repair_failed": "未能补齐指定来源",
    "checking citation contract": "检查引用格式与来源",
    "citation contract checked": "引用校验完成",
    "validated answer": "回答通过校验",
    "continue search": "继续查找",
    "checking references": "核查参考文献",
    "using literal matches": "使用字面匹配结果",
    "narrative_unknown_or_unaudited_citation": "正文含未核验的引用",
    "narrative_uncited_substantive_block": "正文缺少引用",
    "narrative_missing_reference_pair": "缺少正文与书目双出处",
    "narrative_missing_target_paper": "缺少指定论文",
    "empty_narrative": "正文为空",
    "missing_same_paper_pair": "未找到同篇正文与书目的对应关系",
    "local_index_error": "本地索引异常",
}

_METRICS = {
    "round": "轮次",
    "calls": "调用次数",
    "initial_hits": "初始命中",
    "hits": "命中",
    "rewritten_hits": "改写后命中",
    "candidate_limit": "候选上限",
    "parents": "父块",
    "chars": "字符数",
    "chunks": "证据块",
    "facts": "事实",
    "missing": "缺失",
    "missing_facts": "缺失事实",
    "papers": "论文",
    "matches": "匹配",
    "occurrences": "出现次数",
    "returned": "已返回",
    "new_regions": "新增区域",
    "passages": "片段",
    "candidates": "候选",
    "read": "已读",
    "candidate_pages": "候选页",
    "model_selected": "选中页",
    "answer_gaps": "回答缺项",
    "validated": "已核验",
    "complete_regions": "已读区域",
}


def bilingual(value):
    return f"{_LABELS[value]} ({value})" if value in _LABELS else value


def step_line(step):
    action, status = step.get("action", ""), step.get("status", "")
    detail = step.get("detail", "")
    translated = [_LABELS[key] for key in (action, status) if key in _LABELS]
    if action == "stop_exploration":
        translated = [_LABELS[action]]
    reason = detail.partition(";")[0].removeprefix("mode=")
    if reason in _LABELS:
        translated.append(_LABELS[reason])
    for field in detail.split(";"):
        key, _, value = field.partition("=")
        if key in _METRICS and re.fullmatch(r"\d+(?:/\d+)?", value):
            translated.append(f"{_METRICS[key]} {value}")
    original = " · ".join(filter(None, (action, status, detail)))
    return "  |  ".join(filter(None, (" · ".join(translated), original)))


def trace_lines(steps):
    return "\n".join(step_line(step) for step in steps)
