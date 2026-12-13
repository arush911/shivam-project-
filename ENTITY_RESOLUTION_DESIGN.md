# Deterministic Entity & Relationship Resolution Design

**Module Scope:** `app/knowledge_base.py`, `app/extractor.py`, `app/predicate_registry.py`

---

## 1. Strict Deterministic Principles

- **Zero Probabilistic / Neural NLP:** Entity normalization, similarity scoring, and type taxonomy use only Unicode normalization (`NFKC`), regular expressions, pure-Python Jaro-Winkler / Jaccard similarity, and explicit dictionary/ontology lookup.
- **No Silent Auto-Merging of Uncertain Names:** Similar surface strings that differ by numeric identifiers (e.g., `Sensor W` vs. `Sensor W1`, `Sensor W2`), distinct type heads (`Delta Systems` vs. `Delta Robotics`), or surname collisions (`Mr. Sharma` with multiple full names) are kept as separate canonical entities and surfaced in `possible_matches` for explicit confirmation or rejection.

---

## 2. Canonical Entity Registry Schema

Each canonical entity stored in `KnowledgeBase` maintains:

- `canonical_key` (`normalize_key(label)`): whitespace-collapsed lowercase NFKC key.
- `entity_id`: stable `ENT0001`, `ENT0002`, ... assigned deterministically.
- `label` (`entity_display[canonical_key]`): canonical display surface label.
- `entity_type` (`_infer_entity_type(key)`): inferred deterministically from extracted `is_a` / `serves_as` / `located_in` roles, honorific prefixes, and lexical domain vocabularies (`person`, `organization`, `location`, `system_device`, `concept_metric`, `entity`).
- `aliases` (`canonical_to_aliases[canonical_key]`): registered acronyms, honorific variants, and safe punctuation-folded surface forms.
- `doc_mentions` (`entity_doc_mentions[canonical_key][doc_id]`): exact surface strings observed in each individual source document.
- `resolution_status`: `"uncertain_candidate"` | `"multi_doc_resolved"` | `"single_doc_verified"`.

---

## 3. Resolution Cascade

1. **Exact Normalized Key (`normalize_key`):** Matches identical normalized names across documents.
2. **Registered Acronym & Explicit Alias Lookup (`alias_to_canonical`):** Resolves explicit document-extracted parenthetical definitions unless flagged in `ambiguous_acronyms` / `ambiguous_mentions`.
3. **Conservative Punctuation-Fold Matching (`punctuation_fold_key`):** Safely folds hyphens/periods/slashes (`Controller-X` ↔ `Controller X`, `Motor-Y` ↔ `Motor Y`) only when normalized form is `>= 4` chars and maps uniquely (`len(fold_matches) == 1`).
4. **Order-Independent Honorific & Unambiguous Surname Resolution (`_record_surname_for_entity`):** Matches `"Mr Scully"` ↔ `"Paul Scully"` regardless of ingestion order, automatically demoting earlier tentative links back to pending ambiguity if a second distinct person shares the surname.
5. **Uncertain Candidate Generation (`refresh_possible_matches`):**
   - Computes `_jaro_winkler(fold_a, fold_b)` and token Jaccard across distinct entities.
   - Records candidates (`sim >= 0.87`, high token+lexical overlap, `nums_a != nums_b` with `sim >= 0.86`, or `ambiguous_mentions`) as `MATCH::<key_a>::<key_b>` with `status="pending"` without merging nodes or triples.
   - Supports explicit `confirm_entity_match(match_id)` (merges aliases, document mentions, `supporting_sources`, updates triples, and recomputes inferences) and `reject_entity_match(match_id)`.

---

## 4. Relationship Registry & Asymmetric Guarantees

`app/predicate_registry.py` and `app/extractor.py` preserve strict semantic boundaries:

- Retained non-equivalence guards (`NON_EQUIVALENT_PAIRS`): `created_by != supplied_by`, `owns != manages`, `owned_by != managed_by`.
- Added 7 relationship `PredicateSpec` entries (`installed_in`, `connected_to`, `communicates_with`, `controls`, `monitors`, `depends_on`, `produces`) with `original_predicate` stored verbatim on every extracted `Fact` so both normalized graph labels and original source wording are always inspectable.
