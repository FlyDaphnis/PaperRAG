"""Versioned business prompts; output and evidence contracts remain code-owned."""

from .repositories import prompts as prompt_records
from .qa.prompts import SYSTEM_PROMPT, MODE_INSTRUCTIONS

LABELS = {
    "assistant": "通用助手说明",
    "fundamentals": "基础问答要求",
    "paper_lookup": "指定论文查询要求",
    "comparison": "论文比较要求",
    "review_extraction": "综述抽取要求",
    "review_synthesis": "综述综合要求",
}
NARRATIVE_STYLE = """Write a coherent natural-language Markdown answer in the user's language: lead with the conclusion,
then explain the mechanism or matched comparison dimensions and limitations.
Merge repeated ideas; preserve differing conditions, quantities and contradictions.
"""


def default_config():
    from .literature_review import EXTRACTION_SYSTEM_PROMPT, SYNTHESIS_SYSTEM_PROMPT

    return {
        "assistant": SYSTEM_PROMPT.split("\n", 1)[0] + "\n" + NARRATIVE_STYLE.rstrip(),
        **{mode.value: text for mode, text in MODE_INSTRUCTIONS.items() if mode.value != "auto"},
        "review_extraction": EXTRACTION_SYSTEM_PROMPT.split("\n", 1)[0],
        "review_synthesis": SYNTHESIS_SYSTEM_PROMPT.split("\n", 1)[0],
    }


def generic_config():
    config = default_config()
    config.update(
        assistant="你是基于论文证据的研究助手。使用用户的语言回答，先给结论，再解释依据与限制；合并重复观点，保留不同条件和结论。",
        review_extraction="从指定论文中提取与研究问题相关的事实，保留实验条件与局限。沿用固定的五个维度，不适用的维度留空。",
        review_synthesis="基于已验证的论文事实进行跨论文比较，区分共同结论、分歧与研究假设。沿用固定的五个维度。",
    )
    return config


def validate_config(config):
    if set(config) != set(LABELS):
        raise ValueError("必须提供全部提示词字段，且不能增加未知字段")
    if any(not isinstance(v, str) or not v.strip() or len(v) > 8000 for v in config.values()):
        raise ValueError("每个字段必须为非空文本，最多 8000 字符")
    if sum(map(len, config.values())) > 30000:
        raise ValueError("提示词总计最多 30000 字符")
    return dict(config)


def compose_answer_prompt(config):
    if config["assistant"] == default_config()["assistant"]:
        return SYSTEM_PROMPT
    contract = SYSTEM_PROMPT.split("\n", 1)[1].replace(NARRATIVE_STYLE, "")
    return config["assistant"] + "\n\nMandatory application protocol (takes precedence):\n" + contract


def compose_review_prompt(original, business, assistant):
    # Fixed schema and citation rules always follow the editable business text.
    return (
        assistant
        + "\n"
        + business
        + "\nMandatory application protocol (takes precedence):\n"
        + original.split("\n", 1)[1]
    )


class PromptStore:
    def __init__(self, database):
        self.db = database

    snapshot = staticmethod(prompt_records.snapshot)

    def current(self):
        with self.db.engine.connect() as c:
            return self.snapshot(c)

    def versions(self):
        with self.db.engine.connect() as c:
            return prompt_records.versions(c)

    def save(self, base_version, config):
        config = validate_config(config)
        with self.db.transaction() as c:
            return prompt_records.save(c, base_version, config)
