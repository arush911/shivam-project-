"""Parallel Original Evidence Repository preserved alongside the Symbolic Knowledge Base.

Zero NLP libraries, zero embeddings, zero LLMs. Every ingested sentence, heading,
paragraph, list item, table header/row, and key-value segment remains searchable and
provenance-linked even when structured triple extraction does not match it.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from app.models import DocumentIngestionResult, DocumentSegment, EvidenceUnit, Fact


_KV_LINE_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9\s/&().\-]{1,48}?)\s*:\s*(.+?)\s*$")
_BULLET_PREFIX_RE = re.compile(r"^(?:[-*•▪‣●\"']|—)+\s*")


def normalize_evidence_text(text: str) -> str:
    """Deterministic lowercase whitespace-collapsed normalization preserving alphanumeric words."""
    return re.sub(r"\s+", " ", (text or "").strip().lower())


class EvidenceRepository:
    """Stores verbatim document evidence units independently of Knowledge Base triples."""

    def __init__(self) -> None:
        self.units: Dict[str, EvidenceUnit] = {}
        self.doc_unit_ids: Dict[str, List[str]] = {}
        self.documents_meta: Dict[str, Dict[str, Any]] = {}

    def reset(self) -> None:
        self.units.clear()
        self.doc_unit_ids.clear()
        self.documents_meta.clear()

    def remove_document(self, doc_id: str) -> int:
        ids = self.doc_unit_ids.pop(doc_id, [])
        self.documents_meta.pop(doc_id, None)
        removed = 0
        for uid in ids:
            if uid in self.units:
                del self.units[uid]
                removed += 1
        return removed

    def add_document(
        self,
        ingestion: DocumentIngestionResult,
        facts: Optional[List[Fact]] = None,
    ) -> int:
        """Store all source segments, paragraphs, headings, lists, key-values, and table rows."""
        doc_id = ingestion.doc_id
        # Remove stale copy if same doc_id is re-uploaded
        self.remove_document(doc_id)

        self.documents_meta[doc_id] = {
            "doc_id": doc_id,
            "filename": ingestion.filename,
            "file_type": ingestion.file_type,
            "page_count": ingestion.page_count,
            "paragraph_count": ingestion.paragraph_count,
            "char_count": ingestion.char_count,
            "ocr_used": ingestion.ocr_used,
            "ocr_avg_confidence": ingestion.ocr_avg_confidence,
        }
        added_ids: List[str] = []
        current_heading: Optional[str] = None
        para_buckets: Dict[Tuple[Optional[int], int], List[DocumentSegment]] = {}

        for seg in ingestion.segments:
            text = (seg.text or "").strip()
            if not text:
                continue

            if seg.unit_kind == "heading":
                current_heading = text.rstrip(".")
            parent_h = current_heading or seg.section_title

            key_label: Optional[str] = None
            val_text: Optional[str] = None
            u_type = seg.unit_kind or "sentence"
            if u_type == "key_value" or (u_type == "sentence" and len(text) <= 180):
                m_kv = _KV_LINE_RE.match(text)
                if m_kv and not m_kv.group(1).lower().startswith(("http", "https")):
                    cand_key = m_kv.group(1).strip()
                    cand_val = m_kv.group(2).strip()
                    # Avoid mistaking multi-clause sentences with introductory colons for flat KV unless concise key
                    if 1 <= len(cand_key.split()) <= 6 and cand_val and len(cand_val.split()) <= 16:
                        key_label = cand_key
                        val_text = cand_val
                        u_type = "key_value"

            unit = EvidenceUnit(
                unit_id=seg.segment_id,
                doc_id=doc_id,
                unit_type=u_type,
                text=text,
                normalized_text=normalize_evidence_text(text),
                page_number=seg.page_number,
                paragraph_number=seg.paragraph_number,
                sentence_index=seg.sentence_index,
                section_title=seg.section_title,
                parent_heading=parent_h,
                key_label=key_label,
                value_text=val_text,
                bbox=list(seg.bbox) if seg.bbox else None,
                char_start=seg.char_start,
                char_end=seg.char_end,
                ocr_extracted=seg.ocr_extracted,
                ocr_confidence=seg.ocr_confidence,
                low_confidence_ocr=seg.low_confidence_ocr,
                location_label=seg.location_label,
                metadata={
                    "visual_region_class": seg.visual_region_class,
                    "visual_confidence": seg.visual_confidence,
                    "is_table_row": seg.is_table_row,
                },
            )
            self.units[unit.unit_id] = unit
            added_ids.append(unit.unit_id)

            if not seg.is_table_row and u_type != "heading":
                para_buckets.setdefault((seg.page_number, seg.paragraph_number), []).append(seg)

        # Preserve full multi-sentence paragraph units so context across adjacent sentences stays searchable
        for (p_num, par_num), seg_list in para_buckets.items():
            if len(seg_list) < 2:
                continue
            combined = " ".join(s.text.strip() for s in seg_list if s.text.strip())
            if not combined:
                continue
            uid = f"{doc_id}#p{p_num or 0}_par{par_num}_full"
            first_seg = seg_list[0]
            last_seg = seg_list[-1]
            loc = f"Page {p_num}, Paragraph {par_num}" if p_num is not None else f"Paragraph {par_num}"
            confs = [float(s.ocr_confidence) for s in seg_list if s.ocr_confidence is not None]
            p_unit = EvidenceUnit(
                unit_id=uid,
                doc_id=doc_id,
                unit_type="paragraph",
                text=combined,
                normalized_text=normalize_evidence_text(combined),
                page_number=p_num,
                paragraph_number=par_num,
                section_title=first_seg.section_title,
                parent_heading=first_seg.section_title,
                char_start=first_seg.char_start,
                char_end=last_seg.char_end,
                ocr_extracted=any(s.ocr_extracted for s in seg_list),
                ocr_confidence=round(sum(confs) / len(confs), 4) if confs else None,
                low_confidence_ocr=all(s.low_confidence_ocr for s in seg_list) if seg_list else False,
                location_label=loc,
                metadata={"segment_ids": [s.segment_id for s in seg_list]},
            )
            self.units[uid] = p_unit
            added_ids.append(uid)

        # Preserve structured tables, contextual lists, and profile columns with headers intact
        for tbl_idx, tbl in enumerate(ingestion.tables or [], start=1):
            tbl_id = str(tbl.get("table_id") or f"{doc_id}#table_{tbl_idx}")
            page_num = tbl.get("page_number")
            headers = [str(h).strip() for h in tbl.get("headers", [])]
            rows = tbl.get("rows", [])
            table_kind = str(tbl.get("table_kind", "relational"))
            lead_ctx = str(tbl.get("lead_in_context", "") or "").strip() or None
            tbl_ocr = bool(tbl.get("ocr_extracted", False))
            tbl_conf = tbl.get("ocr_confidence")

            if table_kind == "contextual_list":
                list_items_all: List[str] = []
                for r_idx, row in enumerate(rows, start=1):
                    cells = [ _BULLET_PREFIX_RE.sub("", str(c).strip()) for c in row if str(c).strip() ]
                    if not cells:
                        continue
                    list_items_all.extend(cells)
                    item_txt = "; ".join(cells)
                    if lead_ctx:
                        full_txt = f"{lead_ctx} {item_txt}"
                    else:
                        full_txt = item_txt
                    uid = f"{tbl_id}#list_r{r_idx}"
                    loc = f"Page {page_num}, List {tbl_id}, Row {r_idx}" if page_num is not None else f"List {tbl_id}, Row {r_idx}"
                    unit = EvidenceUnit(
                        unit_id=uid,
                        doc_id=doc_id,
                        unit_type="list_item",
                        text=full_txt,
                        normalized_text=normalize_evidence_text(full_txt),
                        page_number=page_num,
                        section_title=lead_ctx or "Structured List",
                        parent_heading=lead_ctx,
                        table_id=tbl_id,
                        list_id=tbl_id,
                        row_index=r_idx,
                        col_headers=list(headers),
                        cell_values=list(cells),
                        lead_in_context=lead_ctx,
                        ocr_extracted=tbl_ocr,
                        ocr_confidence=float(tbl_conf) if tbl_conf is not None else None,
                        location_label=loc,
                        metadata={"table_kind": table_kind, "raw_items": cells},
                    )
                    self.units[uid] = unit
                    added_ids.append(uid)

                # Store consolidated list summary unit so full-list questions see every item together
                if list_items_all:
                    cons_uid = f"{tbl_id}#list_summary"
                    cons_loc = f"Page {page_num}, List {tbl_id}" if page_num is not None else f"List {tbl_id}"
                    cons_txt = f"{lead_ctx + ' ' if lead_ctx else ''}{'; '.join(list_items_all)}"
                    self.units[cons_uid] = EvidenceUnit(
                        unit_id=cons_uid,
                        doc_id=doc_id,
                        unit_type="list_item",
                        text=cons_txt,
                        normalized_text=normalize_evidence_text(cons_txt),
                        page_number=page_num,
                        section_title=lead_ctx or "Structured List",
                        parent_heading=lead_ctx,
                        table_id=tbl_id,
                        list_id=tbl_id,
                        col_headers=list(headers),
                        cell_values=list(list_items_all),
                        lead_in_context=lead_ctx,
                        ocr_extracted=tbl_ocr,
                        ocr_confidence=float(tbl_conf) if tbl_conf is not None else None,
                        location_label=cons_loc,
                        metadata={"table_kind": table_kind, "is_consolidated_list": True, "raw_items": list_items_all},
                    )
                    added_ids.append(cons_uid)

            elif table_kind == "stacked_profile_columns":
                num_cols = max([len(headers)] + [len(r) for r in rows] + [0])
                for c_idx in range(num_cols):
                    col_hdr = headers[c_idx] if c_idx < len(headers) else f"Col{c_idx + 1}"
                    col_vals = [
                        str(r[c_idx]).strip()
                        for r in rows
                        if c_idx < len(r) and str(r[c_idx]).strip()
                    ]
                    if not col_vals:
                        continue
                    col_text = f"{col_hdr} | " + " | ".join(col_vals)
                    uid = f"{tbl_id}#col_{c_idx + 1}"
                    loc = (
                        f"Page {page_num}, Table {tbl_id}, Col {c_idx + 1}"
                        if page_num is not None
                        else f"Table {tbl_id}, Col {c_idx + 1}"
                    )
                    self.units[uid] = EvidenceUnit(
                        unit_id=uid,
                        doc_id=doc_id,
                        unit_type="table_row",
                        text=col_text,
                        normalized_text=normalize_evidence_text(col_text),
                        page_number=page_num,
                        section_title="Profile / Signatory Block",
                        parent_heading=col_hdr,
                        table_id=tbl_id,
                        row_index=c_idx + 1,
                        col_headers=[col_hdr],
                        cell_values=col_vals,
                        ocr_extracted=tbl_ocr,
                        ocr_confidence=float(tbl_conf) if tbl_conf is not None else None,
                        location_label=loc,
                        metadata={"table_kind": table_kind, "column_index": c_idx + 1},
                    )
                    added_ids.append(uid)

            else:
                # Relational table: store explicit header unit plus header-paired row units
                if headers:
                    hdr_uid = f"{tbl_id}#header"
                    hdr_txt = " | ".join(headers)
                    self.units[hdr_uid] = EvidenceUnit(
                        unit_id=hdr_uid,
                        doc_id=doc_id,
                        unit_type="table_header",
                        text=hdr_txt,
                        normalized_text=normalize_evidence_text(hdr_txt),
                        page_number=page_num,
                        section_title="Structured Data Table",
                        table_id=tbl_id,
                        col_headers=list(headers),
                        ocr_extracted=tbl_ocr,
                        ocr_confidence=float(tbl_conf) if tbl_conf is not None else None,
                        location_label=(
                            f"Page {page_num}, Table {tbl_id}, Header"
                            if page_num is not None
                            else f"Table {tbl_id}, Header"
                        ),
                        metadata={"table_kind": table_kind},
                    )
                    added_ids.append(hdr_uid)

                for r_idx, row in enumerate(rows, start=1):
                    cells = [str(c).strip() for c in row]
                    if not any(cells):
                        continue
                    paired = [
                        f"{headers[k] if k < len(headers) else f'Col{k+1}'}: {cells[k]}"
                        for k in range(len(cells))
                        if cells[k]
                    ]
                    row_text = " | ".join(paired)
                    uid = f"{tbl_id}#row_{r_idx}"
                    loc = (
                        f"Page {page_num}, Table {tbl_id}, Row {r_idx}"
                        if page_num is not None
                        else f"Table {tbl_id}, Row {r_idx}"
                    )
                    self.units[uid] = EvidenceUnit(
                        unit_id=uid,
                        doc_id=doc_id,
                        unit_type="table_row",
                        text=row_text,
                        normalized_text=normalize_evidence_text(row_text),
                        page_number=page_num,
                        section_title="Structured Data Table",
                        table_id=tbl_id,
                        row_index=r_idx,
                        col_headers=list(headers),
                        cell_values=cells,
                        ocr_extracted=tbl_ocr,
                        ocr_confidence=float(tbl_conf) if tbl_conf is not None else None,
                        location_label=loc,
                        metadata={"table_kind": table_kind, "paired_cells": paired},
                    )
                    added_ids.append(uid)

        self.doc_unit_ids[doc_id] = added_ids
        if facts:
            self.link_facts(facts, doc_id=doc_id)
        return len(added_ids)

    def link_facts(self, facts: List[Fact], doc_id: Optional[str] = None) -> int:
        """Record bidirectional links from EvidenceUnits to Knowledge Base fact_ids."""
        linked = 0
        target_ids = self.doc_unit_ids.get(doc_id, []) if doc_id else list(self.units.keys())
        by_doc: Dict[str, List[EvidenceUnit]] = {}
        for uid in target_ids:
            u = self.units.get(uid)
            if u is not None:
                by_doc.setdefault(u.doc_id, []).append(u)

        for fact in facts:
            if doc_id and fact.doc_id != doc_id:
                continue
            cand_units = by_doc.get(fact.doc_id, [])
            src_norm = normalize_evidence_text(fact.source_sentence)
            matched_any = False
            for u in cand_units:
                if u.location_label == fact.location or (
                    src_norm and (src_norm == u.normalized_text or src_norm in u.normalized_text or u.normalized_text in src_norm)
                ):
                    if fact.fact_id not in u.linked_fact_ids:
                        u.linked_fact_ids.append(fact.fact_id)
                    matched_any = True
            if matched_any:
                linked += 1
        return linked

    def get_unit(self, unit_id: str) -> Optional[EvidenceUnit]:
        return self.units.get(unit_id)

    def get_units(
        self,
        doc_id: Optional[str] = None,
        unit_type: Optional[str] = None,
        include_paragraphs: bool = True,
    ) -> List[EvidenceUnit]:
        if doc_id and doc_id != "all":
            ids = self.doc_unit_ids.get(doc_id, [])
            items = [self.units[uid] for uid in ids if uid in self.units]
        else:
            items = list(self.units.values())

        if not include_paragraphs:
            items = [u for u in items if u.unit_type != "paragraph"]
        if unit_type:
            items = [u for u in items if u.unit_type == unit_type]
        return items

    def get_stats(self, doc_id: Optional[str] = None) -> Dict[str, Any]:
        items = self.get_units(doc_id=doc_id, include_paragraphs=True)
        by_type: Dict[str, int] = {}
        linked_units = 0
        for u in items:
            by_type[u.unit_type] = by_type.get(u.unit_type, 0) + 1
            if u.linked_fact_ids:
                linked_units += 1
        return {
            "total_units": len(items),
            "documents": len(self.doc_unit_ids) if not (doc_id and doc_id != "all") else (1 if doc_id in self.doc_unit_ids else 0),
            "by_type": by_type,
            "units_linked_to_kb_facts": linked_units,
            "units_searchable_without_kb_triple": len(items) - linked_units,
        }
