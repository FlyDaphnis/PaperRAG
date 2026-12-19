"""Coordinate fact assessment, bounded retrieval and one draft-driven recovery pass."""

from __future__ import annotations

from collections import defaultdict
import time

from ..qa.evidence import EvidencePlan, split_evidence_spans
from ..models import AgentStep, AnswerMode, EvidenceSufficiency, SearchHit
from ..qa.source_scope import needs_pair
from .assessment import Need, assess, record_locked_scope, record_needs
from .recovery import lookup, neighbors, origin, repack
from .references import missing_pairs, reference_windows


class EvidenceLoop:
    """The model may suggest keywords. Only Python decides scope, reads and limits."""

    def __init__(self, service, question, scope, mode, emit):
        self.service = service
        self.question = question
        self.scope = scope
        self.emit = emit
        self.deadline = time.monotonic() + 60
        self.calls = 0
        self.rounds = 1
        self.queries = set()
        self.preserved = set()
        self.needs: list[Need] = []
        self.origins = defaultdict(list)
        self.paired = bool(scope and needs_pair(question))
        self.restricted = bool(scope and scope.restricted)
        self.complex = mode == AnswerMode.comparison or self.paired
        self.targets = {paper["paper_id"]: paper for paper in scope.papers} if scope else {}
        self.index = getattr(service.retriever, "bm25", service.retriever)
        self.parents = getattr(self.index, "parents", {})
        self.enabled = bool(service.corpus_tools and self.parents and not (scope and scope.error))
        self.can_retry = self.enabled and not self.restricted

    def step(self, name, status, detail):
        self.emit(AgentStep(action=name, status=status, detail=detail))

    def _reserve(self, key):
        if self.calls >= 8 or time.monotonic() >= self.deadline or key in self.queries:
            return False
        self.calls += 1
        self.queries.add(key)
        return True

    def _load(self):
        if self.origins:
            return
        excluded = set(getattr(self.service.corpus_tools, "excluded", ()))
        for parent in self.parents.values():
            if parent.paper_id in self.targets and parent.paper_id not in excluded:
                self.origins[parent.paper_id].append(parent)
        for values in self.origins.values():
            values.sort(key=origin)

    def _references(self, plan: EvidencePlan) -> list[SearchHit]:
        selected = {item.hit.chunk_id for item in plan.evidence}
        results = []
        for paper_id, paper in self.targets.items():
            if not self._reserve(("links", paper_id)):
                break
            bodies = None
            if self.restricted:
                bodies = [item.hit for item in plan.evidence if item.hit.paper_id == paper_id]
            hits, numbers = reference_windows(
                self.question,
                paper,
                self.origins[paper_id],
                selected,
                bodies,
            )
            results.extend(hits)
            self.step(
                "lookup_reference",
                "succeeded" if numbers else "partial",
                f"paper={paper['alias']};linked_numbers={numbers}",
            )
        return results

    def _lookup(self, paper_id: str, query: str) -> list[SearchHit]:
        if not self._reserve(("search", paper_id, " ".join(query.lower().split()))):
            return []
        try:
            added = lookup(self.index, paper_id, query)
        except (RuntimeError, ValueError, TimeoutError, OSError):
            self.step("targeted_search", "failed", "local_index_error")
            return []
        self.step(
            "targeted_search",
            "succeeded",
            f"paper={self.targets[paper_id]['alias']};parents={len(added)}",
        )
        return added

    def _adjacent(self, initial: list[SearchHit]) -> list[SearchHit]:
        result = []
        for paper_id, parents in self.origins.items():
            anchors = {hit.parent_id or hit.chunk_id for hit in initial if hit.paper_id == paper_id}
            if anchors and self._reserve(("neighbors", paper_id, tuple(sorted(anchors)))):
                result.extend(neighbors(parents, anchors))
        if result:
            self.step("expand_neighbors", "succeeded", f"candidates={len(result)}")
        return result

    def _pack(self, plan: EvidencePlan, additions: list[SearchHit]) -> EvidencePlan:
        if not additions:
            return plan
        anchors = self.preserved | {anchor for need in self.needs for anchor in need.anchors}
        updated = repack(
            plan,
            additions,
            question=self.question,
            budget=self.service.budget,
            known_aliases=self.service.known_aliases,
            anchors=anchors,
            targets=self.targets,
            restricted=self.restricted,
        )
        if updated is plan:
            return plan
        previous = {item.hit.chunk_id for item in plan.evidence}
        changed = {item.hit.chunk_id for item in updated.evidence} - previous
        self.rounds += 1
        self.step(
            "supplement_retrieve",
            "succeeded",
            f"round={self.rounds};new_regions={len(changed)};calls={self.calls}",
        )
        return updated

    def links_present(self, spans):
        return not missing_pairs(self.targets, spans)

    def check_links(self, raw, by_span_id):
        if raw.evidence_sufficiency != EvidenceSufficiency.sufficient:
            return
        citations = [
            by_span_id[citation.span_id]
            for claim in raw.claims
            for citation in claim.citations
            if citation.span_id in by_span_id
        ]
        if not self.links_present(citations):
            self.step("citation_link", "partial", "missing_same_paper_pair")
            raw.evidence_sufficiency = EvidenceSufficiency.partial
            raw.missing_information.append("未核实正文引用编号与同篇论文书目条目的双向对应。")

    def record_coverage(self, plan: EvidencePlan) -> None:
        present = {item.hit.paper_id for item in plan.evidence}
        ids = set(self.targets) or present
        missing = ids - present
        if self.paired:
            missing.update(missing_pairs(ids, plan.evidence))
        chars = sum(len(item.text) for item in plan.evidence)
        self.step(
            "source_coverage",
            "partial" if missing else "succeeded",
            f"papers={len(ids)};body_reference_pair={self.paired};missing={len(missing)};chars={chars}",
        )

    def _finish_recovery(self, plan, additions):
        updated = self._pack(plan, additions)
        self.step(
            "reflect",
            "succeeded" if updated is not plan else "blocked",
            "new_evidence" if updated is not plan else "no_new_evidence",
        )
        return updated

    def prepare(self, plan: EvidencePlan) -> EvidencePlan:
        """Before generation, recover facts missing from the requested sources."""
        if not self.enabled:
            return plan
        if self.restricted and not self.paired:
            record_locked_scope(self.scope, self.step)
            return plan
        if not self.complex and not plan.missing_requested_aliases:
            return plan
        if not self.targets:
            for item in plan.evidence:
                self.targets.setdefault(item.hit.paper_id, {"alias": item.hit.alias})
                if len(self.targets) >= 4:
                    break
        if not self.targets or time.monotonic() >= self.deadline:
            return plan
        self._load()
        self.needs.extend(
            assess(
                self.service.client,
                self.question,
                plan,
                self.targets,
                self.paired,
                self.step,
            )
        )
        missing = record_needs(self.needs, self.targets, self.step)
        if not missing and not self.paired:
            return plan

        self.step("reflect", "started", f"missing_facts={missing};link_references={self.paired}")
        additions = self._references(plan) if self.paired else []
        if not self.restricted and missing:
            per_paper = defaultdict(list)
            for need in self.needs:
                if not need.anchors:
                    per_paper[need.paper_id].append(need.query)
            for paper_id, queries in sorted(per_paper.items()):
                additions.extend(self._lookup(paper_id, " ".join(queries)[:400]))
            additions.extend(self._adjacent([item.hit for item in plan.evidence] + additions))
        return self._finish_recovery(plan, additions)

    def retry(self, raw, plan: EvidencePlan) -> EvidencePlan:
        """After generation, use reported gaps to search without losing cited passages."""
        if not self.can_retry or self.rounds >= 3 or time.monotonic() >= self.deadline:
            return plan
        if (
            raw.evidence_sufficiency not in ("partial", "insufficient")
            and raw.core_question_supported is not False
        ):
            return plan
        if not self.targets:
            for item in plan.evidence[:3]:
                self.targets[item.hit.paper_id] = {"alias": item.hit.alias}
        self._load()
        by_span = {span.span_id: span.hit.chunk_id for span in split_evidence_spans(plan.evidence)}
        self.preserved.update(
            by_span[citation.span_id]
            for claim in raw.claims
            for citation in claim.citations
            if citation.span_id in by_span
        )
        gaps = raw.missing_information or [raw.reason]
        self.step("reflect", "started", f"answer_gaps={len(gaps)};round={self.rounds}")
        additions = []
        for paper_id in self.targets:
            query = " ".join(gaps)[:360]
            missing = [need.query for need in self.needs if need.paper_id == paper_id and not need.anchors]
            additions.extend(self._lookup(paper_id, (" ".join(missing) + " " + query)[:540]))
        additions.extend(self._adjacent([item.hit for item in plan.evidence] + additions))
        return self._finish_recovery(plan, additions)
