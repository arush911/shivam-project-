"""End-to-end Symbolic Document QA Pipeline coordinator."""

from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from app.answer_arbitrator import AnswerArbitrator
from app.answer_generator import AnswerGenerator
from app.evidence_repository import EvidenceRepository
from app.extractor import RuleBasedExtractor
from app.extractive_qa import ExtractiveEvidenceAnswerer
from app.graph_analytics import GraphAnalytics
from app.ingestion import DocumentIngestor
from app.knowledge_base import KnowledgeBase, normalize_key
from app.lexical_search import DeterministicQuestionAnalyzer, LexicalEvidenceIndex
from app.models import AnswerResult, DocumentIngestionResult, Fact, ReasoningStep
from app.predicate_registry import get_registry_summary
from app.question_processor import QuestionProcessor
from app.reasoning import SymbolicReasoningEngine


class SymbolicQAPipeline:
    """Coordinates document ingestion, visual layout analysis, rule extraction, KB construction, and QA."""

    def __init__(self) -> None:
        self.ingestor = DocumentIngestor()
        self.extractor = RuleBasedExtractor()
        self.kb = KnowledgeBase()
        self.evidence_repo = EvidenceRepository()
        self.search_index = LexicalEvidenceIndex()
        self.extractive_qa = ExtractiveEvidenceAnswerer()
        self.engine = SymbolicReasoningEngine(self.kb)
        self.question_processor = QuestionProcessor(self.kb)
        self.answer_generator = AnswerGenerator(self.engine)
        self.last_ingestion: Optional[DocumentIngestionResult] = None
        self._last_arbitrated_answer: Optional[AnswerResult] = None

        # Multi-document & operational telemetry registry
        self.documents: Dict[str, Dict[str, Any]] = {}
        self._doc_extracted_facts: Dict[str, List[Fact]] = {}
        self._doc_raw_bytes: Dict[str, bytes] = {}
        self.analytics = GraphAnalytics(self)
        self.questions_processed: int = 0
        self.visual_classifications_performed: int = 0
        self.recent_operations: List[Dict[str, Any]] = []

    def _log_op(self, op_type: str, detail: str, status: str = "ok") -> None:
        self.recent_operations.insert(
            0,
            {
                "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                "operation": op_type,
                "detail": detail,
                "status": status,
            },
        )
        self.recent_operations = self.recent_operations[:25]

    def process_file(
        self,
        file_path: str | Path,
        append: bool = False,
        enable_visual: bool = True,
        enable_ocr: bool = True,
    ) -> Dict[str, Any]:
        """Ingest a file from disk, extract triples, and run forward chaining."""
        t0 = time.perf_counter()
        path = Path(file_path)
        ingestion = self.ingestor.ingest_file(
            path, enable_visual=enable_visual, enable_ocr=enable_ocr
        )
        raw_bytes = path.read_bytes() if (ingestion.success and path.exists() and path.is_file()) else None
        return self._apply_ingestion(ingestion, append=append, elapsed_ms=(time.perf_counter() - t0) * 1000.0, raw_bytes=raw_bytes)

    def process_bytes(
        self,
        raw_bytes: bytes,
        filename: str,
        append: bool = False,
        enable_visual: bool = True,
        enable_ocr: bool = True,
    ) -> Dict[str, Any]:
        """Ingest uploaded bytes, extract triples, and run forward chaining."""
        t0 = time.perf_counter()
        ingestion = self.ingestor.ingest_bytes(
            raw_bytes, filename=filename, enable_visual=enable_visual, enable_ocr=enable_ocr
        )
        return self._apply_ingestion(ingestion, append=append, elapsed_ms=(time.perf_counter() - t0) * 1000.0, raw_bytes=raw_bytes)

    def get_raw_document_bytes(self, doc_id: str) -> Optional[bytes]:
        return self._doc_raw_bytes.get(doc_id)

    def _apply_ingestion(
        self,
        ingestion: DocumentIngestionResult,
        append: bool,
        elapsed_ms: float = 0.0,
        raw_bytes: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        self.last_ingestion = ingestion
        vis_regions = int(ingestion.visual_summary.get("total_regions", 0)) if ingestion.visual_summary else 0

        if not ingestion.success:
            if not append:
                self.visual_classifications_performed = vis_regions
            else:
                self.visual_classifications_performed += vis_regions
            self.documents[ingestion.doc_id] = {
                "doc_id": ingestion.doc_id,
                "filename": ingestion.filename,
                "file_type": ingestion.file_type,
                "status": "failed",
                "error": ingestion.error,
                "warnings": list(ingestion.warnings),
                "extracted_facts": 0,
                "sentence_count": 0,
                "page_count": ingestion.page_count,
                "ocr_used": ingestion.ocr_used,
                "visual_summary": ingestion.visual_summary,
                "visual_pages": ingestion.visual_pages,
                "raw_text": "",
                "processing_ms": round(elapsed_ms, 2),
                "ingested_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            }
            self._log_op("Ingestion Failed", f"{ingestion.filename}: {ingestion.error}", status="error")
            return {
                "success": False,
                "ingestion": ingestion.to_dict(),
                "extracted_count": 0,
                "inferred_count": 0,
                "kb_stats": self.kb.get_stats(),
                "error": ingestion.error,
            }

        if not append:
            self.kb.clear()
            self.evidence_repo.reset()
            self.search_index.rebuild([])
            self.documents.clear()
            self._doc_extracted_facts.clear()
            self._doc_raw_bytes.clear()
            self._last_arbitrated_answer = None
            self.answer_generator._last_answer = None
            self.visual_classifications_performed = vis_regions
            self.questions_processed = 0
        else:
            self.visual_classifications_performed += vis_regions

        if raw_bytes is not None:
            self._doc_raw_bytes[ingestion.doc_id] = raw_bytes

        doc_meta = {
            "doc_id": ingestion.doc_id,
            "filename": ingestion.filename,
            "file_type": ingestion.file_type,
            "page_count": ingestion.page_count,
            "paragraph_count": ingestion.paragraph_count,
            "sentence_count": len(ingestion.segments),
            "char_count": ingestion.char_count,
            "ocr_used": ingestion.ocr_used,
            "visual_regions": vis_regions,
        }
        self.kb.register_document_metadata(ingestion.doc_id, doc_meta)

        extracted_facts = self.extractor.extract_from_ingestion(ingestion)
        for ef in extracted_facts:
            if not ef.filename:
                ef.filename = ingestion.filename
        self._doc_extracted_facts[ingestion.doc_id] = list(extracted_facts)
        added_extracted = self.kb.add_facts(extracted_facts)
        for alias_short, alias_full in self.extractor.extract_explicit_aliases(ingestion.segments):
            self.kb.register_alias(alias_short, alias_full, doc_id=ingestion.doc_id)
        inferred_facts = self.engine.run_forward_chaining()
        self.kb.refresh_possible_matches()
        doc_kb_facts = [
            f
            for f in self.kb.get_all_facts(fact_type="extracted")
            if f.doc_id == ingestion.doc_id
            or any(s.get("doc_id") == ingestion.doc_id for s in f.supporting_sources)
        ]
        evidence_units_added = self.evidence_repo.add_document(ingestion, facts=doc_kb_facts or extracted_facts)
        self.search_index.rebuild(self.evidence_repo.get_units(include_paragraphs=True))

        self.documents[ingestion.doc_id] = {
            "doc_id": ingestion.doc_id,
            "filename": ingestion.filename,
            "file_type": ingestion.file_type,
            "status": "ingested",
            "error": None,
            "warnings": list(ingestion.warnings),
            "extracted_facts": added_extracted,
            "evidence_units": evidence_units_added,
            "sentence_count": len(ingestion.segments),
            "paragraph_count": ingestion.paragraph_count,
            "page_count": ingestion.page_count,
            "char_count": ingestion.char_count,
            "ocr_used": ingestion.ocr_used,
            "ocr_avg_confidence": ingestion.ocr_avg_confidence,
            "visual_summary": ingestion.visual_summary,
            "visual_pages": ingestion.visual_pages,
            "raw_text": ingestion.raw_text,
            "segments": [s.to_dict() for s in ingestion.segments],
            "processing_ms": round(elapsed_ms, 2),
            "ingested_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        }
        self._log_op(
            "Document Ingested",
            f"{ingestion.filename} ({added_extracted} extracted, {len(inferred_facts)} inferred, {evidence_units_added} evidence units, {vis_regions} visual regions)",
            status="ok",
        )

        return {
            "success": True,
            "ingestion": ingestion.to_dict(),
            "extracted_count": added_extracted,
            "raw_extracted_count": len(extracted_facts),
            "inferred_count": len(inferred_facts),
            "evidence_units_count": evidence_units_added,
            "evidence_stats": self.evidence_repo.get_stats(),
            "kb_stats": self.kb.get_stats(),
            "warnings": ingestion.warnings,
            "processing_ms": round(elapsed_ms, 2),
        }

    def delete_document(self, doc_id: str) -> bool:
        """Incrementally remove a document and update provenance/facts cleanly."""
        if doc_id not in self.documents:
            return False

        self.documents.pop(doc_id, None)
        self._doc_extracted_facts.pop(doc_id, None)
        self._doc_raw_bytes.pop(doc_id, None)
        self.visual_classifications_performed = sum(
            int((d.get("visual_summary") or {}).get("total_regions", 0)) for d in self.documents.values()
        )
        self.evidence_repo.remove_document(doc_id)
        self.search_index.rebuild(self.evidence_repo.get_units(include_paragraphs=True))
        self.kb.remove_document(doc_id)
        self._last_arbitrated_answer = None
        self.answer_generator._last_answer = None

        if self.kb.facts:
            self.engine.recompute_inferences()

        self._log_op("Document Deleted", f"Removed '{doc_id}' and incrementally updated Knowledge Base.", status="ok")
        return True

    @staticmethod
    def _build_evidence_followup(question: str, prev: Optional[AnswerResult]) -> AnswerResult:
        """Assemble grounded provenance for Inspect Evidence across both Path A triples and Path B passages."""
        if prev is None or (not prev.supporting_facts and not prev.supporting_passages):
            return AnswerResult(
                question=question,
                direct_answer="No prior supported answer is available in this session to inspect evidence for.",
                status="Abstained (Insufficient Evidence)",
                answerable=False,
                reasoning_steps=[
                    ReasoningStep(
                        step_number=1,
                        mechanism="Provenance Lookup",
                        description="No prior supported answer with stored supporting facts or passages exists.",
                    ).to_dict()
                ],
                abstention_reason="missing_prior_evidence",
                answer_state="insufficient_evidence",
                confidence=0.0,
                answer_type="abstention",
                answer_source="none",
                uncertainty_status="insufficient_evidence",
            )

        if prev.supporting_facts:
            ev_summary = "; ".join(
                f"[{f['fact_id']}] ({f['subject']}, {f['predicate']}, {f['object']}) — {f['location']}"
                for f in prev.supporting_facts
            )
            step_desc = f"Retrieved {len(prev.supporting_facts)} supporting triple(s) from the previous answer."
            fact_ids = [f["fact_id"] for f in prev.supporting_facts]
        else:
            ev_summary = "; ".join(
                f"[{p['unit_id']}] ({p.get('section_title') or p.get('unit_type', 'passage')}) — {p.get('location', 'Document')}"
                for p in prev.supporting_passages
            )
            step_desc = f"Retrieved {len(prev.supporting_passages)} supporting original evidence passage(s) from the previous answer."
            fact_ids = []

        return AnswerResult(
            question=question,
            direct_answer=f"Evidence for previous question ('{prev.question}'): {ev_summary}",
            status=prev.status,
            answer_state=prev.answer_state,
            confidence=prev.confidence,
            answerable=True,
            supporting_facts=list(prev.supporting_facts),
            supporting_passages=list(prev.supporting_passages),
            source_sentences=list(prev.source_sentences),
            document_locations=list(prev.document_locations),
            reasoning_steps=[
                ReasoningStep(
                    step_number=1,
                    mechanism="Provenance Lookup",
                    description=step_desc,
                    fact_ids=fact_ids,
                ).to_dict()
            ],
            fact_origin=prev.fact_origin,
            conflicts=list(prev.conflicts),
            parsed_question={"raw_question": question, "question_type": "evidence_query"},
            answer_type=prev.answer_type,
            answer_source=prev.answer_source,
            uncertainty_status=prev.uncertainty_status,
            discrepancy_report=prev.discrepancy_report,
        )

    def ask(self, question: str, doc_id: Optional[str] = None) -> AnswerResult:
        """Parse a user question and return an explainable dual-path arbitrated answer.

        Combines Path A (Symbolic Knowledge Graph Reasoning) and Path B (Lexical +
        Extractive Answering over EvidenceRepository), scoped cleanly to `doc_id` if given.
        """
        self.questions_processed += 1

        # Handle Inspect Evidence follow-up cleanly across Path A, Path B, and multi-doc scope
        q_clean_check = question.strip().rstrip("?.! ").lower()
        if q_clean_check in {
            "what evidence supports this answer",
            "show evidence",
            "show provenance",
            "what is the evidence for that",
        }:
            ans = self._build_evidence_followup(question, self._last_arbitrated_answer)
            self._log_op("Question Answered", f"'{question}' -> {ans.status}", status="ok" if ans.answerable else "warn")
            return ans

        scoped_doc = doc_id if (doc_id and doc_id != "all") else None
        if scoped_doc and scoped_doc in self._doc_extracted_facts:
            if len(self._doc_extracted_facts) == 1:
                parsed = self.question_processor.parse(question)
                path_a = self.answer_generator.answer(parsed)
                kb_entities = list(self.kb.entity_display.values())
            else:
                scoped_kb = KnowledgeBase()
                scoped_kb.enable_entity_resolution_v2 = self.kb.enable_entity_resolution_v2
                scoped_kb.enable_conflict_safe_inference = self.kb.enable_conflict_safe_inference
                scoped_kb.add_facts(self._doc_extracted_facts[scoped_doc])
                for alias, canonical in self.kb.alias_to_canonical.items():
                    sources = self.kb._alias_sources.get(alias)
                    if sources and scoped_doc not in sources:
                        continue
                    if normalize_key(canonical) in scoped_kb.entity_display:
                        scoped_kb.register_alias(alias, scoped_kb.entity_display[normalize_key(canonical)], doc_id=scoped_doc)
                scoped_engine = SymbolicReasoningEngine(
                    scoped_kb, enable_conflict_safe_inference=self.engine.enable_conflict_safe_inference
                )
                scoped_engine.run_forward_chaining()
                scoped_qp = QuestionProcessor(scoped_kb)
                scoped_ag = AnswerGenerator(scoped_engine)
                path_a = scoped_ag.answer(scoped_qp.parse(question))
                kb_entities = list(scoped_kb.entity_display.values())
        else:
            parsed = self.question_processor.parse(question)
            path_a = self.answer_generator.answer(parsed)
            kb_entities = list(self.kb.entity_display.values())

        analysis = DeterministicQuestionAnalyzer.analyze(question, kb_entities=kb_entities)
        candidates = self.search_index.search(
            analysis,
            doc_id=scoped_doc,
            top_k=8,
            include_paragraphs=True,
        )
        path_b = self.extractive_qa.answer(analysis, candidates, self.evidence_repo, doc_id=scoped_doc)
        ans = AnswerArbitrator.arbitrate(path_a, path_b, analysis=analysis)

        if ans.answerable:
            self._last_arbitrated_answer = ans
            self.answer_generator._last_answer = ans

        self._log_op("Question Answered", f"'{question}' -> {ans.status}", status="ok" if ans.answerable else "warn")
        return ans

    def get_evidence_overview(
        self,
        doc_id: Optional[str] = None,
        unit_type: Optional[str] = None,
        limit: int = 200,
    ) -> Dict[str, Any]:
        """Return parallel EvidenceRepository statistics and stored evidence units."""
        units = self.evidence_repo.get_units(doc_id=doc_id, unit_type=unit_type, include_paragraphs=True)
        return {
            "stats": self.evidence_repo.get_stats(doc_id=doc_id),
            "units": [u.to_dict() for u in units[: max(1, limit)]],
            "total_matching": len(units),
        }

    def search_evidence(
        self,
        query: str,
        doc_id: Optional[str] = None,
        top_k: int = 8,
        include_paragraphs: bool = True,
    ) -> Dict[str, Any]:
        """Run deterministic question analysis and lexical ranking over original evidence units."""
        kb_entities = list(self.kb.entity_display.values())
        analysis = DeterministicQuestionAnalyzer.analyze(query, kb_entities=kb_entities)
        candidates = self.search_index.search(
            analysis,
            doc_id=doc_id,
            top_k=top_k,
            include_paragraphs=include_paragraphs,
        )
        return {
            "query": query,
            "doc_id": doc_id or "all",
            "question_analysis": analysis.to_dict(),
            "candidates": [c.to_dict() for c in candidates],
            "count": len(candidates),
        }

    def get_reasoning_explorer_data(self) -> Dict[str, Any]:
        """Return forward-chaining derivations, rules, and initial vs inferred facts."""
        extracted = self.kb.get_all_facts(fact_type="extracted")
        inferred = self.kb.get_all_facts(fact_type="inferred")
        rule_lookup = {r["rule_id"]: r for r in self.engine.get_rule_definitions()}

        derivations: List[Dict[str, Any]] = []
        for inf in inferred:
            premises = [self.kb.get_fact(pid).to_dict() for pid in inf.premise_ids if self.kb.get_fact(pid)]
            rule_meta = rule_lookup.get(inf.rule_id, {})
            derivations.append(
                {
                    "fact_id": inf.fact_id,
                    "conclusion": f"({inf.subject}, {inf.predicate}, {inf.object})",
                    "subject": inf.subject,
                    "predicate": inf.predicate,
                    "object": inf.object,
                    "rule_id": inf.rule_id,
                    "rule_name": rule_meta.get("name", inf.rule_id),
                    "rule_explanation": rule_meta.get("explanation", inf.explanation),
                    "premises": premises,
                    "location": inf.location,
                }
            )

        return {
            "initial_fact_count": len(extracted),
            "inferred_fact_count": len(inferred),
            "rules": self.engine.get_rule_definitions(),
            "initial_facts": [f.to_dict() for f in extracted],
            "derivations": derivations,
        }

    def get_transparency_metadata(self) -> Dict[str, Any]:
        """Return full technical transparency info on rules, templates, and limits."""
        return {
            "techniques": [
                {
                    "name": "Knowledge Representation",
                    "description": "Typed Subject-Predicate-Object (SPO) triples with canonical entity indexing and provenance metadata.",
                },
                {
                    "name": "Rule-Based Information Extraction",
                    "description": "Ordered deterministic regular-expression grammar rules with zero statistical/NLP models.",
                },
                {
                    "name": "Visual Document Understanding (ResNet-18)",
                    "description": "Transfer-learned ResNet-18 CNN classifying page layout regions (Paragraph/Text, Heading/Title, Table, Figure/Image, List) on CUDA or CPU.",
                },
                {
                    "name": "Knowledge Graph Construction",
                    "description": "Directed labeled multigraph with outgoing/incoming adjacency lists and conflict detection.",
                },
                {
                    "name": "Forward Chaining",
                    "description": "Iterative fixpoint rule application deriving transitive class, part-whole, spatial, and inherited facts.",
                },
                {
                    "name": "Backward Chaining",
                    "description": "Goal-driven recursive proof search with cycle prevention and premise provenance expansion.",
                },
                {
                    "name": "Graph Traversal",
                    "description": "Breadth-First Search (BFS) shortest-path discovery and multi-hop chain traversal.",
                },
                {
                    "name": "Provenance & Safe Abstention",
                    "description": "Every answer cites source sentences, document locations, and rule chains; conflicting or unsupported queries abstain.",
                },
            ],
            "extraction_rules": self.extractor.get_rule_definitions(),
            "inference_rules": self.engine.get_rule_definitions(),
            "predicate_registry": get_registry_summary(),
            "question_templates": self.question_processor.get_supported_patterns(),
            "extraction_limitations": self.extractor.EXTRACTION_LIMITATIONS,
            "prohibited_technologies_used": False,
        }

    def get_suggested_questions(self, doc_id: Optional[str] = None) -> Dict[str, Any]:
        """Generate deterministic question suggestions grounded in active document facts."""
        all_facts = self.kb.get_all_facts()
        if doc_id and doc_id != "all":
            scoped_facts = [f for f in all_facts if f.doc_id == doc_id]
        else:
            scoped_facts = all_facts

        if not scoped_facts:
            return {
                "mode": "generic",
                "doc_id": doc_id or "all",
                "heading": "Generic Question Examples (May Abstain Unless Present in Selected Document)",
                "suggestions": [
                    {"label": "Definition: What does <TERM> stand for?", "question": "What does <TERM> stand for?"},
                    {"label": "Role: Who is the <ROLE>?", "question": "Who is the <ROLE>?"},
                    {"label": "Location: Where is <ENTITY> located?", "question": "Where is <ENTITY> located?"},
                    {"label": "Usage: What does <ENTITY> use?", "question": "What does <ENTITY> use?"},
                ],
            }

        suggestions: List[Dict[str, str]] = []
        seen_q: Set[str] = set()

        def _add(label: str, q_str: str) -> None:
            if q_str not in seen_q and len(suggestions) < 6:
                seen_q.add(q_str)
                suggestions.append({"label": label, "question": q_str})

        for f in scoped_facts:
            if f.predicate == "stands_for":
                _add(f"Definition: What does {f.subject} stand for?", f"What does {f.subject} stand for?")
        role_candidates = [
            f for f in scoped_facts
            if f.predicate in {"serves_as", "role"}
            and "," not in f.object
            and 2 <= len(f.object.split()) <= 5
            and not re.search(r"\bdept\b|\bsem\b", f.object, re.I)
        ]
        # Prefer capitalized role titles (avoid fused OCR tokens or noisy descriptors)
        role_candidates.sort(
            key=lambda f: (0 if "mentor" in f.object.lower() or "lead" in f.object.lower() or "chair" in f.object.lower() or "director" in f.object.lower() else 1, len(f.object))
        )
        for f in role_candidates:
            _add(f"Role: Who is the {f.object}?", f"Who is the {f.object}?")
            break
        for f in scoped_facts:
            if f.predicate == "covers":
                q_txt = (
                    f"Which disciplines are covered by {f.subject}?"
                    if "disciplines" in f.source_sentence.lower()
                    else f"What does {f.subject} cover?"
                )
                _add(f"Coverage: {q_txt}", q_txt)
                break
        for f in scoped_facts:
            if f.predicate == "provides":
                q_txt = f"What does {f.subject} provide?"
                _add(f"Provisions: {q_txt}", q_txt)
                break
        for f in scoped_facts:
            if f.predicate == "uses":
                _add(f"Usage: What does {f.subject} use?", f"What does {f.subject} use?")
                break
        for f in scoped_facts:
            if f.predicate == "located_in":
                _add(f"Location: Where is {f.subject} located?", f"Where is {f.subject} located?")
                break
        for f in scoped_facts:
            if f.predicate == "founded_in":
                _add(f"Founded: When was {f.subject} established?", f"When was {f.subject} established?")
                break

        return {
            "mode": "document_grounded",
            "doc_id": doc_id or "all",
            "heading": "Document-Grounded Question Suggestions (Derived from Active KB Facts)",
            "suggestions": suggestions,
        }
