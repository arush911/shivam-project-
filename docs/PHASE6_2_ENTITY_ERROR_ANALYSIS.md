# Phase 6.2 Entity Error & Resolution Analysis

**Project:** AI-Based Document Question Answering System  
**Modules Audited:** [`app/extractor.py`](../app/extractor.py), [`app/knowledge_base.py`](../app/knowledge_base.py), [`app/pipeline.py`](../app/pipeline.py), [`app/models.py`](../app/models.py)

---

## 1. Entity Boundary & Surface Normalisation Repairs Implemented

1. **Single-Letter Leading Token Protection (`_clean_phrase`):**
   - **Baseline Defect:** `_clean_phrase` stripped `"A"` unconditionally, distorting standalone identifier `'A'` (`P62-UNIT` boundary corruption).
   - **Phase 6.2 Fix:** `_clean_phrase` strips determiner `'a '` / `'an '` only when followed by >=2 words or lowercase nouns while preserving standalone `'A'` (`"A"`, `"Zone A"`). Verified in unit & entity boundary tests.

2. **Regex Upper Bound Lifting (`{0,60}` -> `{0,85}?` / `{0,240}?`) & Valid Multi-Word Entity Preservation:**
   - Widened subject/object character spans deterministically while guarding boundary safety against multi-verb finite clauses (`_is_boundary_safe`).

3. **Alphanumeric & Quantitative Rig Count Extraction (`EXT_QUANT_RIGS`, priority `17`):**
   - **DEV Case (`dev_doc_14_robotics_lab_extension.txt`):** *"The Tactile Perception Wing operates 6 dual-arm rigs."* previously yielded `("Tactile Perception Wing", "uses", "6 dual-arm rigs")`.
   - **Phase 6.2 Output:** Emits `("Tactile Perception Wing", "dual_arm_rigs", "6")` cleanly while preserving alphanumeric identifiers (`AUD-2025-MC09`).

4. **OCR Title-Case / CamelCase Preservation (`_doc_surface_case_map` in `dev_doc_08`):**
   - **DEV Case (`dev_doc_08_scanned_medcore_clean.png`):** Baseline emitted distorted `"Medcore Clinical Network"` (`audit_score = 98.6 percent`, `audit_year = 2024`).
   - **Phase 6.2 Output (`audit_phase6_2_entities.py`):** Recovers canonical CamelCase `"MedCore Clinical Network"` directly during extraction via document-scoped surface-casing alignment.

5. **Leading List-Item Qualifier Stripping (`Lot 1` in `dev_doc_15`):**
   - **DEV Case (`dev_doc_15_real_procurement_tor.txt`):** Baseline `"Lot 1 | covers | awareness courses on Accounting"` matched FP signature `AUD62_068`.
   - **Phase 6.2 Output:** Strips `"awareness courses on "` from coordinated item 1 while preserving `"Lot 1"` scope -> `("Lot 1", "covers", "Accounting")`, plus `"Statistics"`, `"Macro-economics"`, `"Banking fundamentals"`.

6. **Deceased Date Point-Event Interval & Honorific Separation (`Ervin Graf` in `dev_doc_10`):**
   - Baseline: `("Mr Ervin Graf", "deceased_date", "20 July", valid_from="20 July", valid_to="20 July")`.
   - Phase 6.2: `subject="Ervin Graf"`, `surface_subject="Mr Ervin Graf"`, `valid_from="20 July"`, `valid_to=None` (fixing the erroneous self-closing `valid_to="20 July"` interval).

---

## 2. Order-Independent Surname Consolidation, Collision Demotion & Alias Provenance

### Architectural Changes (`KnowledgeBase`)
- **Non-Person Guard (`_NON_PERSON_TOKENS`) & Capitalisation Requirement (`_is_person_full_name_tokens`):**
  Every core name token must be Title/Uppercase-initial and outside `_NON_PERSON_TOKENS` (roles such as `director`/`chairman`, instruments such as `spectrometer`, institutional nouns such as `laboratory`/`clearing`). This prevents common multi-word domain noun phrases from falsely entering the surname index.
- **Reverse-Arrival Consolidation (`_consolidate_entity_into`):**
  Verified in `audit_phase6_2_entities.py` (`reverse_order_unambiguous_consolidation = true`): when `"Mr Scully"` arrives before `"Paul Scully"`, `_record_surname_for_entity` retroactively merges `"Mr Scully"` into `"Paul Scully"` while preserving original `surface_subject` / `surface_object` metadata.
- **Order-Independent Collision Demotion (`_demote_collided_surname`):**
  Verified across all arrival permutations (`order_independent_surname_collision_safe = true`): introducing `"Mary Smith"` after `"John Smith"` + `"Mr Smith"` revokes the tentative `"mr smith -> john smith"` alias, quarantines `"smith"` and `"mr smith"` in `ambiguous_mentions`, and migrates facts back to their original `surface_subject`/`surface_object`.
- **Document-Scoped Alias Provenance & Safe Deletion (`document_aliases` / `remove_document`):**
  `SymbolicQAPipeline._apply_ingestion` passes `doc_id=ingestion.doc_id` to `kb.register_alias(...)`. Conflicting aliases across documents (e.g., `ASC` meaning two different entities) move to `ambiguous_mentions`. Deleting the sole source document prunes its exclusive aliases during `remove_document(...)`.

---

## 3. Residual & Deferred Entity Errors

| Error Case | Document | Observed Behavior | Classification |
|---|---|---|---|
| `AUD62_090`: `Ervin Graf | deceased_date | 20 July` | `dev_doc_10_real_otc_stkaf_2002.txt` | Subject & `valid_to=None` fixed, but year `2002` appears only in surrounding paragraphs/document title, not the deceased sentence. | Deferred cross-sentence temporal coreference |
| Pronoun/anaphoric entities (`"They"`, `"These"`, `"This facility"`) | `dev_doc_02`, `dev_doc_10` | Safely skipped/not falsely bound as proper entities. | Deferred cross-sentence anaphora |
| DEV `ambiguous_mentions` | DEV 15 docs | `0` spurious ambiguities (`{}`). Only explicit multi-candidate names (`CoreLab Alpha`/`CoreLab Beta`) trigger QA clarification. | Verified clean |
