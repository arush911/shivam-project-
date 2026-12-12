# Phase 6.2 Relation Direction, Negation Scope, Coordination & Conflict-Safe Inference Analysis

**Project:** AI-Based Document Question Answering System  
**Modules Audited:** [`app/extractor.py`](../app/extractor.py), [`app/predicate_registry.py`](../app/predicate_registry.py), [`app/reasoning.py`](../app/reasoning.py), [`app/knowledge_base.py`](../app/knowledge_base.py)

---

## 1. Voice Direction, Provenance Gate & Registry Safeguards

- **Voice Telemetry (`Stage_3` Raw DEV Facts = 231):**
  `active=149`, `table=55`, `passive=18`, `copular=5`, `passive_to_prohibition=2`, `passive_participle=1`, `passive_modal_prohibition=1`.
- **Active vs. Passive Role Disambiguation (`_extract_phase62_structured_facts`):**
  - Supports clean subject/object inversion across `acquired` (`acquired_by` / active `acquired`), `appointed`, `owns`/`owned_by`, `managed_by`, `supplied_by`, `created_by`, and trailing participial passives (`EXT_TRAILING_PASSIVE`: `"DICOM Archive Server managed by MedCore Clinical Network"` -> `("DICOM Archive Server", "managed_by", "MedCore Clinical Network")`).
  - Dual-`by` phrases (agency vs temporal deadline `"by Q4"`) distinguish agentive objects from temporal modifiers without swapping target and timeframe.
  - `predicate_registry.py` enforces strict asymmetry (`NON_EQUIVALENT_PAIRS` now includes `owns`/`manages` and `owned_by`/`managed_by`, preventing invalid conflation).
- **Confidence & Uncertainty Gate (`_validate_candidate_relation`, `KnowledgeBase.add_fact`):**
  Speculative hedges (`"possibly"`, `"allegedly"`, `"rumored"`, `uncertainty_status != "certain"`) and invalid provenance flags (`provenance_valid=False`) are excluded from entering verified KB triples.

---

## 2. Negation Scope, Modal Prohibition & Coordination Improvements

| Pattern / In-Scope Backlog Case | Baseline Behavior (`Stage_0`) | Phase 6.2 Behavior (`Stage_3`) | Verification Result |
|---|---|---|---|
| **Negated Existential Distance (`dev_doc_12`, P60-DROP-18)** | Dropped silently | `Welding operation | minimum_aircraft_distance | 35 feet` (`EXT_QUANT_MIN_DIST`) | Exact TP (`AUD62`) |
| **Passive Modal Prohibition (`dev_doc_12`, FP Fix)** | Emitted inverted negative `("welding operations", "permits", "work on fuel systems", polarity="negative")` (`AUD62_027`) | Emits positive prohibition (`"Welding operations", "prohibits", "open fuel tanks"`, `"Welding operations", "prohibits", "work on fuel systems"`) | Baseline FP eliminated (`Stage_0 -> Stage_3` audited FP reduced `3 -> 1`) |
| **Modal Passive `equipped with` Coordination (`dev_doc_12`, P60-DROP-16)** | Dropped silently | `A welding shop | equipped_with |` `fire prevention and extinguishing equipment`, `proper tables`, `tool storage`, `ventilation` (4 separate facts) | `4/4` TP |
| **Role Conjunction with Shared Org (`dev_doc_11`, `#12`)** | Partial/collapsed role string; `Mr Easson` co-founder lost | `Mr Easson` -> `serves_as` `"co-founder of EG Property Group"` + `"Executive Chairman of EG Property Group"`; `Mr Clark` -> `"Managing Partner of Minter Ellison"` + `"CEO of Minter Ellison"` + preserved `ceo_of` `"Minter Ellison"` | `+1` DEV single-hop / role fidelity preserved (`V2-DEV-0139`, `V2-DEV-0302` intact) |
| **Audit Identification Relation (`dev_doc_06`, `P60-DROP-06`)** | Dropped silently | `("Audit Record Reference AUD-2025-MC09", "audits", "legacy documentation")` (`EXT_AUDITS_1`) | Exposes `V2-DEV-0253` benchmark annotation mismatch |
| **Procures Coordinated Objects (`dev_doc_04`)** | Omitted under `Stage_0` flags | Separates `high-temperature alloys` and `turbomachinery assemblies` cleanly (`EXT_PROCURES_1`) | `2/2` TP |

---

## 3. Conflict-Safe Symbolic Inference Fix (`#16` Priority Defect)

### Root Cause in Phase 6.1
In `Stage_0`–`Stage_2`, `SymbolicReasoningEngine` checked only direct conflicts on derived target triples, allowing forward chaining rule `R3_LOCATION_BY_PART` (`Oncology Imaging Lab part_of St. Jude Diagnostics Center` + conflicted `St. Jude Diagnostics Center located_in {Whitefield, Bengaluru | Mysuru}`) to propagate two conflicted child inferences (`INF0004` and `INF0018`). Consequently, querying *"Where is Oncology Imaging Lab located?"* answered `"Whitefield, Bengaluru, Bengaluru, Mysuru."`

### Phase 6.2 Fix (`knowledge_base.py`, `reasoning.py`, `pipeline.py`)
1. `KnowledgeBase.get_direct_conflicted_fact_ids()` & `is_fact_conflicted(fid)` track facts participating in contradictory positive (`conflicts`) and polarity (`negative_conflicts`) disputes.
2. `SymbolicReasoningEngine` suppresses derivation from any conflicted premise across:
   - `run_forward_chaining()` (logs each blocked derivation in `suppressed_conflict_inferences`),
   - `_prove_goal()` backward chaining (blocks both conflicted leaf matches and conflicted intermediate rule steps),
   - `reason_compositional_multihop()`.
3. Incremental document addition (`KnowledgeBase.prune_conflicted_inferences()`) and `SymbolicQAPipeline.delete_document()` (`self.engine.recompute_inferences()`) dynamically withdraw previously derived facts when a new conflict arrives and restore legitimate derivations if the conflicting document is deleted.

### Measured DEV Effect
- **Conflicted Inferred Facts:** `2` (`INF0004`, `INF0018`) -> **`0`** (`suppressed_count = 2`).
- **Oncology Imaging Lab Probe:** `"Whitefield, Bengaluru, Bengaluru, Mysuru."` -> **`"Bengaluru."`**

---

## 4. Remaining Relation Errors & Annotation Anomalies

1. **`V2-DEV-0253` Annotation Anomaly (`dev_questions.json`):**  
   `V2-DEV-0253` expects `"AUD-2025-MC09"` from *"Audit Record Reference AUD-2025-MC09 identifies discrepancies in legacy documentation."* (`dev_doc_06`), yet labels `expected_answerable: false`. `Stage_3` rightly retrieves `"Audit Record Reference AUD-2025-MC09."`, counting `+1` spurious `"unsupported"` in automated scoring against the unmodified annotation file.
2. **Table / Multi-Document & Cross-Sentence Gaps:** Quantitative comparison (`3/10` frozen comparison) and cross-document reasoning (`8/19` DEV `multi_doc`, `7/19` Frozen `multi_doc`) are primarily constrained by Phase 4 table/cross-sentence coverage and deferred 10 backlog rules, not active inference errors.
