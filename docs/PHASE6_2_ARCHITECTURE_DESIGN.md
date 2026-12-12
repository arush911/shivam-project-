# Phase 6.2 Architecture & Technical Design Specification
## Deterministic Entity and Relation Understanding

**Project:** AI-Based Document Question Answering System  
**Anchor Checkpoint:** `e3283eaf1be72ff54526a0b2989d6ce0fe51b806` (built over `phase-6.1-clause-understanding` `188a3be952fd8eea97ffdf9e34caecd4de65b665`)  
**Scope Policy:** Zero NLP libraries (`spaCy`, `NLTK`, `Transformers`), zero LLMs/RAG/embeddings/vector DBs; purely deterministic Python algorithms, explicit grammatical voice/polarity templates, truth-maintenance style conflict guards, and full provenance traceability.

---

## 1. Research Foundation & Classical Deterministic Precedents

Phase 6.2 synthesizes well-established classical symbolic AI and deterministic information-extraction engineering patterns (never claiming theoretical novelty for foundational mechanisms; novelty lies strictly in their unified provenance-safe integration within this domain-agnostic symbolic Document QA pipeline):
1. **Explicit Subcategorization & Voice Normalization Templates** *(Hirst / deterministic syntactic frame mapping)*: Canonicalizing active (`A acquired B`) and passive (`B was acquired by A`) voices onto directed semantic predicates rather than relying on surface NP order.
2. **Negation-Scope & Epistemic Modality Partitioning** *(inspired by rule-based clinical negation triggers such as Chapman et al., NegEx `2001`, distinguishing definite negation from speculative/unconfirmed/contrastive scope)*: Separating explicit negative polarity from modal uncertainty (`may not`), outer-clause uncertainty (`did not confirm that`), absence of evidence (`No evidence indicates`), and correlative additive constructions (`not only ... but also`).
3. **Order-Independent Entity Resolution & Ambiguity Preservation** *(deterministic record-linkage / Fellegi-Sunter inspired blocking without probabilistic scoring)*: Separating surface mentions from canonical entity IDs, revoking tentative auto-bindings when later evidence introduces a collision (`John Smith` + `Mr Smith` + `Mary Smith`), and scoping document-level alias provenance.
4. **Conflict-Aware Truth Maintenance** *(Doyle / TMS dependency tracking)*: Tracking conflict taint along inference chains and recomputing derived assertions cleanly when source conflicts are introduced or removed.

---

## 2. Backward-Compatible Schema Extensions (`app/models.py`)

Additive, default-valued fields preserving all existing callers and JSON serialization:
- **`Fact` additions:**
  - `surface_subject: Optional[str] = None` / `surface_object: Optional[str] = None` (exact pre-canonicalization text extracted from the source span)
  - `voice: str = "active"` (`"active" | "passive" | "copular" | "table" | "inferred"`)
  - `uncertainty_status: str = "certain"` (`"certain" | "conditional" | "uncertain"`)
  - `provenance_valid: bool = True`
- **`CandidateClause` / Audit additions:** Preserve candidate rejection/quarantine dispositions (`ambiguous_mention`, `uncertain_modality`, `absence_of_evidence`, `direction_validation_failed`) in `extractor.uncertain_or_ambiguous_records` without polluting the positive KG.

---

## 3. Section A — Entity Boundary Detection (Module 6.2.1)

1. **Preserve Original Surface Casing (`app/extractor.py`):**
   - Replace `prefix.title()` on uppercase section headers (`_extract_special_temporal_facts`, `EXT_QUANT_AUDIT`) with deterministic canonical matching against known mixed-case entities or untouched surface casing (`MedCore Clinical Network` rather than `Medcore Clinical Network`).
2. **Entity Span Guards & Cleanup (`_clean_entity_span`):**
   - Strip leading determiners carefully only when non-proper (`a/an/the`), while preserving numeric/alphanumeric identifiers (`AUD-2025-MC09`, `CFT-1626`, `AV-70`, `Lot 1..4`), honorifics (recorded on surface while stripped cleanly for canonical resolution), mixed-case technical IDs (`savepv`, `savesharedpv`, `Newz`), and possessives (`Acme's` -> base owner check when resolving).
   - Prevent swallowing finite verbs, descriptive tail clauses (`which is shared between threads` in `_QUALIFIER_PATTERNS`), or leading serial-list category qualifiers (`awareness courses on Accounting` -> strip repeated group introducer `"awareness courses on"` onto topic list items only when serial enumeration applies).
   - **No unrestricted proper-noun guessing:** Spans are captured only within explicit grammatical frame boundaries (`Subject`, `Object`, `Agent`).

---

## 4. Section B — Order-Independent Entity Canonicalisation & Ambiguity Handling (Module 6.2.2)

Fixing the **critical order-dependent surname collision bug** in [`app/knowledge_base.py`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/knowledge_base.py):

1. **Surname Candidate Tracking & Collision Recall:**
   - Maintain `self._surname_to_canonicals: Dict[str, Set[str]]` (indexed for multi-token non-organization person names), `self._auto_surname_aliases: Dict[str, str]` (auto-bound surname keys distinct from manual `register_alias`), and `self.ambiguous_mentions: Dict[str, Set[str]]`.
   - Maintain `self._doc_aliases: Dict[str, Set[Tuple[str, str]]]` so `register_alias(..., doc_id=...)` tracks source attribution.
2. **Case 1 — Collision Detected Later (`"John Smith"`, `"Mr Smith"`, then `"Mary Smith"`):**
   - When `"John Smith"` then `"Mr Smith"` arrive: `_surname_to_canonicals["smith"] == {"john smith"}` (`len == 1`), so facts originally bearing `surface_subject="Mr Smith"` tentatively attach to `"john smith"`.
   - When `"Mary Smith"` later registers: `_surname_to_canonicals["smith"]` grows to `{"john smith", "mary smith"}` (`len > 1`). KB invokes `_demote_ambiguous_surname("smith")`:
     - Removes `"mr smith"` and `"smith"` from `alias_to_canonical`.
     - Records `self.ambiguous_mentions["smith"] = {"John Smith", "Mary Smith"}` and `self.ambiguous_mentions["mr smith"] = {"John Smith", "Mary Smith"}`.
     - Re-homes any stored extracted fact whose `surface_subject` or `surface_object` matches the collided mention back onto its unresolved mention node (`"Mr Smith"`) instead of leaving it silently merged onto `"John Smith"`!
3. **Case 2 — Reverse Arrival Order (`"Mr Scully"` before `"Paul Scully"`):**
   - When `"Mr Scully"` arrives first with `0` full-name candidates, it stores cleanly under `"mr scully"`.
   - When `"Paul Scully"` later registers and `_surname_to_canonicals["scully"] == {"paul scully"}` (`len == 1`), if `"mr scully"` exists as an ambiguous/unresolved honorific-surname key, KB deterministically consolidates `"mr scully"` -> `"paul scully"` and merges its facts cleanly (zero insertion-order sensitivity!).
4. **Department / Subsidiary Non-Conflation & Acronym Safety:**
   - Strictly forbid token-overlap merging; org/department markers (`department`, `division`, `wing`, `lab`, `unit`, `center`, `group`, `subsidiary`) prevent parent/sub-unit conflation.
   - Ambiguous acronyms (`"ACL"` defined for two different expansions across docs) mark the acronym as ambiguous in `ambiguous_mentions` rather than overwriting silently.
   - `remove_document(doc_id)` prunes doc-exclusive aliases cleanly and recomputes surname/inference state.

---

## 5. Section C — Active/Passive Voice & Direction Validation (Modules 6.2.3 & 6.2.4)

### 5.1 Canonical Active/Passive Voice Rules
| Construction Pattern | Surface Examples | Canonical `(Subject, Predicate, Object, Voice)` |
|---|---|---|
| Acquisition (Active / Passive) | `"Acme acquired Beta."` / `"Beta was acquired by Acme."` | `(Acme, acquired, Beta)` |
| Appointment (Active / Passive) | `"Dr Rao appointed Mehta as director."` / `"Mehta was appointed director by Dr Rao."` | `(Dr Rao, appointed, Mehta)` (+ optional `(Mehta, serves_as, director)`) |
| Ownership (Active / Passive) | `"Acme owns Beta."` / `"Beta is owned by Acme."` | `(Beta, owned_by, Acme)` *(aligns with existing KB `owned_by` convention)* |
| Management (Active / Passive) | `"Acme manages Beta."` / `"Beta is managed by Acme."` | `(Beta, managed_by, Acme)` *(aligns with existing KB `managed_by` & DEV `#3`)* |
| Procurement (In-scope `#4`) | `"X procures A and B from Y."` | `(X, procures, A)`, `(X, procures, B)` (+ metadata/qualifier) or `(X, procures, A)` |
| Modal Equipment Passive (`#14`) | `"A welding shop must be equipped with ..."` | `(welding shop, equipped_with, ...)` |
| Audit Attribution (`#6`) | `"Audit Record Reference AUD-2025-MC09 identifies discrepancies in X."` | `(Audit Record Reference AUD-2025-MC09, audits, X)` *(resolves contextual org cleanly)* |
| Quantitative Priority (`uses` vs count) | `"X operates 6 dual-arm rigs."` | Dedicated rule priority `< EXT_USES_1` (`priority=17`) captures `(X, dual_arm_rigs, 6)` cleanly alongside `engineer_count` |

### 5.2 Dual-`by` Passive Disambiguation & Validation Layer (`Module 6.2.4`)
- Handles sentences like `"Beta was acquired by Acme by March 2024"` or `"Sensor was calibrated by Bharat Labs by laser interferometry"`: temporal/method `by`-prepositional tails (`by <Month/Year/Day>` or `by <lowercase/method gerund>`) are peeled as trailing qualifiers first so the true agentive `by <Capitalized Entity>` binds accurately.
- **Pre-Insertion Gate (`_validate_candidate_relation`):** Verifies (1) non-empty `subject` & `object` spans grounded in source sentence, (2) grammatical-role vs predicate direction consistency (`active` agent cannot fill passive-agent slot without explicit inverse transform), (3) non-generic descriptive noun phrase check (rejects generic non-entities like `"The system"` / `"Some equipment"` unless resolved), and (4) `provenance_valid` check.

---

## 6. Section D — Negation Scope & Polarity Discrimination (Module 6.2.5)

Implemented via deterministic ordered pre-rule scope classifier `_analyze_negation_scope(clause)`:
1. **Absence of Evidence (`quarantined_uncertainty`, NO negative fact):** `"No evidence indicates that A owns B."` / `"There is no evidence that ..."` -> logged to `uncertain_or_ambiguous_records` (`absence_of_evidence`); neither positive nor negative fact enters KB.
2. **Modal Uncertainty (`quarantined_uncertainty`, NO negative fact):** `"A may not supply B."` / `"A might not ..."` / `"A could not confirm..."` -> logged (`modal_uncertainty`).
3. **Outer-Clause Non-Confirmation:** `"A did not confirm that B owns C."` -> logs outer negative `(A, confirmed, ...)` or quarantines without emitting either positive or negative `(B, owns, C)`.
4. **Correlative Additive (`positive` expansion):** `"A is not only a supplier but also a manufacturer."` -> strips `"not only ... but also"` to extract two `positive` `is_a` facts (`supplier`, `manufacturer`).
5. **Contrastive Negation Split:**
   - `"A did not acquire B but acquired C."` -> `(A, acquired, B, negative)` + `(A, acquired, C, positive)`.
   - `"A is managed by B, not C."` -> `(A, managed_by, B, positive)` + `(A, managed_by, C, negative)`.
6. **Object-Anchored / Universal Prohibitions (`negative` polarity):**
   - `"A owns no part of B."` -> `(A, owns, B, negative)`.
   - `"A does not own B."` -> `(A, owns, B, negative)`.
   - `"A is not managed by B."` -> `(A, managed_by, B, negative)`.
   - Fix `EXT_NEG_PERMITTED` (`#16` & welding safety): `"During welding operations, open fuel tanks and work on fuel systems are not permitted."` -> `(Welding operations, prohibits, open fuel tanks)` & `(Welding operations, prohibits, work on fuel systems)` (fixing subject casing & relation direction while preserving existing `verify_negation` behavior!); passive `"Y is/are not permitted [near/during Z]"` preserves target action; `"No aircraft are to be within 35 feet of the welding operation."` (`#16`) handles universal negated prohibition (`minimum_aircraft_distance` / `prohibits`).

---

## 7. Section E — Essential Coordination (Module 6.2.6)

- **Coordinated Subjects:** `"A and B acquired C."` -> splits pre-verbal `"<Subj1> and <Subj2>"` when followed by a shared non-copular action verb (`acquired`, `owns`, `manages`, `supplies`, `uses`, `supports`, `provides`), emitting `(A, rel, C)` + `(B, rel, C)`. *(Safeguard: strictly guards `"Asset and Liabilities Management"`-style proper compound entities via verb-agreement/title heuristics and only activates on valid action verbs).*
- **Coordinated Objects & Predicates:** `"A acquired B and C."` (`2` objects), `"A supplies B and manages C."` (`2` finite VPs sharing `A`), `"Mr Easson is co-founder and Executive Chairman of EG Property Group."` (`#12`: binds shared prepositional `"of EG Property Group"` across both roles `"co-founder of EG Property Group"` and `"Executive Chairman of EG Property Group"` cleanly).
- **Sequential Coordination:** `"A acquired B and later sold C to D."` -> preserves temporal marker `later` and emits `(A, acquired, B)` and `(A, sold, C)` without creating cross-pair hallucinations `(A, acquired, C)` or `(B, sold, C)`.

---

## 8. Section F — Conflict-Safe Inference (Module 6.2.7 & Section 6 Critical Fix)

Closing the **`Oncology Imaging Lab -> Mysuru`** defect inside [`app/knowledge_base.py`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/knowledge_base.py) and [`app/reasoning.py`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/reasoning.py):

1. **Conflict Taint Detection (`kb.is_fact_conflicted(fact_id)`):**
   - Collects all fact IDs directly named in active `self.conflicts.values()`, PLUS (transitively) any inferred fact whose `premise_ids` contains a conflicted fact ID.
2. **Forward Chaining Gate (`SymbolicReasoningEngine.run_forward_chaining`):**
   - Controlled by `enable_conflict_safe_inference: bool = True`.
   - Before materializing any derived candidate `self._make_inferred_fact(..., f1, f2)`, check `if self.kb.is_fact_conflicted(f1.fact_id) or self.kb.is_fact_conflicted(f2.fact_id):`:
     - Record in `self.suppressed_conflict_inferences` (auditable diagnostic trace showing WHY `(Oncology Imaging Lab, located_in, Mysuru)` via `[F0009, F0112]` was blocked).
     - **DO NOT insert** into positive `kb.facts`!
   - Thus on DEV: `INF0004` (`Whitefield, Bengaluru` via conflicted `F0008`) and `INF0018` (`Mysuru` via conflicted `F0112`) are suppressed, while **`INF0005` (`Bengaluru` via uncontested `INF0002` + `F0002`)** remains valid and active!
   - Wait — verify downstream QA (`"Where is Oncology Imaging Lab located?"`): since `F0008` and `F0112` conflicted on parent `St. Jude`, neither `Mysuru` nor `Whitefield, Bengaluru` leaks as an unqualified answer (`"Whitefield, Bengaluru, Bengaluru, Mysuru."` is eliminated!), while `"Where is St. Jude Diagnostics Center located?"` continues returning `Conflicting evidence` cleanly!
3. **Backward Rule Decomposition & Graph Traversal Guards (`_prove_goal`, `find_connection_paths`, `traverse_multihop_chain`):**
   - Skip conflicted extracted facts during lazy `_prove_goal` decomposition (`depth >= 0` rule steps) and record suppressed conflict hops cleanly.
4. **Automatic Inference Recomputation (`kb.recompute_inferred_facts` / `engine.recompute_inferences()`):**
   - Whenever `remove_document(doc_id)` runs or a conflict is newly introduced (`add_fact` triggers a new `ConflictRecord` affecting premises of already-materialized `inferred` facts) or resolved (removing the conflicting document), stale inferred facts are stripped and `run_forward_chaining()` cleanly re-evaluates uncontested paths!

---

## 9. Staged Ablation & Verification Plan (Following User Guidelines)

1. **Modified Production Modules:** `app/models.py`, `app/knowledge_base.py`, `app/extractor.py`, `app/reasoning.py`, `app/pipeline.py` *(minimal integration for inference recomputation & ambiguity metadata)*. Preserved untouched: `ingestion.py`, `ocr_extractor.py`, `visual_document_classifier.py`, `main.py`, `cli.py`, `evaluation.py`, `data/`, historical tags & reports.
2. **Staged Implementation & Checkpoints:** Run the full `78`-test suite after each stage + dedicated new Phase 6.2 unit, adversarial, and conflict-inference tests (`tests/test_phase6_2_entities_relations.py`).
3. **Defensible Staged Ablation (`scripts/evaluate_phase6_2.py`):** Compare:
   - `Stage_0_Phase61_Baseline`
   - `Stage_1_Entity_Boundary_And_Resolution` (`6.2.1 + 6.2.2`)
   - `Stage_2_Plus_Voice_Negation_Coord` (`+ 6.2.3/6.2.4/6.2.5/6.2.6`)
   - `Stage_3_Full_Phase62_Conflict_Safe` (`+ 6.2.7 + Conflict-Safe Inference`)
4. **Independent Single-Run Post-Lock Verification:** Strict normalized gold recovery (`/212`), two-run DEV exact determinism, seeded blinded precision audit with Wilson 95% CI, DEV `360`, Phase 1 `20`, `122`-suite (development/regression), and single locked longitudinal run on Frozen `240`.
