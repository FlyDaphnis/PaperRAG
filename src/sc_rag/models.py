from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator


class PageSpan(BaseModel):
    page: int = Field(ge=1)
    start: int = Field(ge=0)
    end: int = Field(ge=1)


class ChunkStructure(BaseModel):
    # Optional for old JSONL records and their Qdrant manifest hashes.
    chunk_type: str | None = None
    reference_number: int | None = None
    table_number: str | None = None
    figure_number: str | None = None
    caption: str | None = None
    section_path: list[str] | None = None
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    chunking_strategy: str | None = None

    def structure(self):
        return self.model_dump(include=set(ChunkStructure.model_fields), exclude_none=True)

    def retrieval_text(self):
        """Synthetic context is for retrieval only. Never use it as a quotation."""
        labels = [name for name in (self.section_path or ()) if name not in self.text]
        if self.reference_number is not None:
            labels.append(f"[{self.reference_number}]")
        if self.caption and self.caption not in self.text:
            labels.append(self.caption[:400])
        return " > ".join(labels) + "\n" + self.text if labels else self.text


class ParentChunk(ChunkStructure):
    parent_id: str
    paper_id: str
    alias: str
    title: str
    page: int = Field(ge=1)
    text: str = Field(min_length=1)
    checksum: str
    page_spans: list[PageSpan] | None = None
    chunking_version: str = "parent-child-v1"


class Chunk(ChunkStructure):
    chunk_id: str
    paper_id: str
    alias: str
    title: str
    page: int = Field(ge=1)
    text: str
    page_spans: list[PageSpan] | None = None
    parent_id: str | None = None
    parent_start: int | None = Field(default=None, ge=0)
    parent_end: int | None = Field(default=None, ge=1)
    parent_checksum: str | None = None
    chunking_version: str | None = None

    @model_validator(mode="after")
    def validate_parent_reference(self) -> "Chunk":
        fields = (self.parent_id, self.parent_start, self.parent_end, self.parent_checksum)
        if any(value is not None for value in fields):
            if any(value is None for value in fields):
                raise ValueError("Child requires complete parent reference and offsets")
            if self.parent_end <= self.parent_start or self.parent_end - self.parent_start != len(self.text):
                raise ValueError("Child offsets must exactly match text length")
        return self


class SearchHit(Chunk):
    redundant_sources: list[dict] = Field(default_factory=list)
    parent_context: ParentChunk | None = Field(default=None, exclude=True)
    matched_child_ids: list[str] = Field(default_factory=list)
    score: float
    rank: int = Field(ge=1)
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rrf_score: float | None = None
    reranker_score: float | None = None


class SearchResponse(BaseModel):
    query: str
    expanded_query: str
    hits: list[SearchHit]


class AnswerMode(str, Enum):
    auto = "auto"
    fundamentals = "fundamentals"
    paper_lookup = "paper_lookup"
    comparison = "comparison"
    deep_search = "deep_search"


class EvidenceSufficiency(str, Enum):
    sufficient = "sufficient"
    partial = "partial"
    insufficient = "insufficient"
    conflicting = "conflicting"


class AnswerStatus(str, Enum):
    answered = "answered"
    partial = "partial"
    abstained = "abstained"


class AnswerRequest(BaseModel):
    question: str = Field(min_length=2)
    mode: AnswerMode = AnswerMode.auto


class Citation(BaseModel):
    evidence_id: str
    span_id: str
    chunk_id: str
    paper_id: str
    alias: str
    title: str
    page: int = Field(ge=1)
    excerpt: str
    matched_child_ids: list[str] = Field(default_factory=list)


class AnswerClaim(BaseModel):
    text: str = Field(min_length=1)
    citations: list[Citation] = Field(min_length=1)


class AgentStep(BaseModel):
    action: str
    status: str
    detail: str = ""


class AgentTrace(BaseModel):
    task_type: AnswerMode
    plan: list[str] = Field(default_factory=list)
    steps: list[AgentStep] = Field(default_factory=list)
    retrieval_rounds: int = Field(default=0, ge=0)
    stop_reason: str = ""


class AnswerResponse(BaseModel):
    question: str
    mode: AnswerMode
    status: AnswerStatus
    answer: str
    claims: list[AnswerClaim]
    evidence_sufficiency: EvidenceSufficiency
    confidence: float = Field(ge=0, le=1)
    reason: str
    missing_information: list[str] = Field(default_factory=list)
    retrieved_chunks: int = Field(ge=0)
    candidate_chunks: int = Field(default=0, ge=0)
    evidence_aliases: list[str] = Field(default_factory=list)
    requested_aliases: list[str] = Field(default_factory=list)
    missing_requested_aliases: list[str] = Field(default_factory=list)
    generation_attempts: int = Field(default=1, ge=0)
    repair_reason: str | None = None
    model: str
    agent_trace: AgentTrace | None = None
    tool_result: dict | None = None


class ReviewDimension(str, Enum):
    method = "method"
    bitstream = "bitstream"
    hardware = "hardware"
    evaluation = "evaluation"
    limitations = "limitations"


class LiteratureReviewRequest(BaseModel):
    topic: str = Field(min_length=3)
    aliases: list[str] = Field(min_length=2, max_length=8)
    chunks_per_paper: int = Field(default=5, ge=1, le=8)


class ReviewFact(BaseModel):
    fact_id: str
    text: str = Field(min_length=1)
    citations: list[Citation] = Field(min_length=1)


class PaperReviewRecord(BaseModel):
    alias: str
    paper_id: str
    title: str
    method: list[ReviewFact] = Field(default_factory=list)
    bitstream: list[ReviewFact] = Field(default_factory=list)
    hardware: list[ReviewFact] = Field(default_factory=list)
    evaluation: list[ReviewFact] = Field(default_factory=list)
    limitations: list[ReviewFact] = Field(default_factory=list)
    missing_dimensions: list[ReviewDimension] = Field(default_factory=list)


class ComparisonCell(BaseModel):
    alias: str
    summary: str
    fact_ids: list[str] = Field(min_length=1)
    citations: list[Citation] = Field(min_length=1)


class EvidenceConflict(BaseModel):
    description: str
    fact_ids: list[str] = Field(min_length=2)
    citations: list[Citation] = Field(min_length=2)


class ComparisonRow(BaseModel):
    dimension: ReviewDimension
    cells: list[ComparisonCell]
    conflicts: list[EvidenceConflict] = Field(default_factory=list)


class ResearchIdea(BaseModel):
    observed_gap: str
    evidence_fact_ids: list[str] = Field(min_length=1)
    evidence: list[Citation] = Field(min_length=1)
    inferred_limitation: str
    hypothesis: str
    proposed_experiment: str
    falsifier: str
    uncertainty: str
    novelty_status: str = "unverified"


class LiteratureReviewResponse(BaseModel):
    topic: str
    requested_aliases: list[str]
    missing_aliases: list[str] = Field(default_factory=list)
    papers: list[PaperReviewRecord]
    comparison: list[ComparisonRow]
    ideas: list[ResearchIdea]
    model: str
    prompt_version: str
