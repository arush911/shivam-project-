# Phase 5.1 Capability-Validation Dataset Documentation

**File:** [`data/phase5_1_capability_suite.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/data/phase5_1_capability_suite.json)  
**Verification Script:** [`scripts/verify_phase5_1_dataset.py`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/scripts/verify_phase5_1_dataset.py)  
**Verification Status:** `PASSED_ZERO_LEAKAGE`

---

## 1. Purpose and Independence Discipline

This dataset was independently authored in Phase 5.1 to stress-test deterministic question parsing, controlled predicate normalization, unit-safe quantitative reasoning, multi-type comparisons, temporal filtering/ordering, negation isolation, conflict/ambiguity detection, and safe abstention across unseen vocabulary without ever inspecting or templated-copying the Phase 2 `frozen_test` split.

## 2. Synthetic Knowledge Base Fixtures (`60` Triples Across `5` New Domains)

1. **Glacier Hydrological Observatory (`p51_gho_profile.txt`):** Alpine monitoring station (`Leh`, `3500 m` vs `4.2 km` elevation, `180 L/s` in `2019` vs `240 L/s` in `2023`, `33.3%` growth, `0` inpatient beds, taxonomy inheritance to `Environmental Monitoring Facility`, separate `created_by` vs `supplied_by`).
2. **Horizon Semiconductor Cleanroom (`p51_hsc_manual.docx`):** Cleanroom & wafer equipment tables (`Gandhinagar` via `city`, unseen `cleanroom_class`, `power_kw` ties `45.0` vs `15.0`, convertible calibration `28 days` vs `2 weeks`, safety prohibitions & negative `is_a` non-propagation guard).
3. **NorthBridge Civil Transit Authority (`p51_nbta_ops.txt`, `p51_nbta_audit.txt`):** Strict `owned_by` vs `managed_by` boundary, cross-doc load-limit contradiction (`450 tonnes` vs `380 tonnes`), explicit zero `0 tonnes` freight capacity, multi-year daily passenger counts (`85000` in `2020`, `110500` in `2024`).
4. **Central Seed Vault & Botanical Archive (`p51_csvba_board.txt`):** Closed vs ongoing director tenures (`valid_from` / `valid_to`), ambiguous prefix entities (`Alpha Cryo Chamber 1` / `2`), accession counts, and negative `uses` isolation.
5. **Boreal Geothermal Array (`p51_bga_plant.txt`, `p51_bga_audit.txt`):** Cross-scale `2.5 MW` power output vs `3000 rpm` incompatible rotor speed, multi-doc spatial contradiction (`Reykjavik` vs `Akureyri`), and disconnected-graph test targets.

## 3. Category Distribution (`122` Manually Annotated Cases)

| Category | Count | Minimum Target | Focus Phenomena |
|---|---:|---:|---|
| `single_hop` | 16 | 15 | Entity ID, unseen table attributes, `city` <-> `located_in`, `owned_by` vs `managed_by`, `created_by` vs `supplied_by` |
| `multi_hop` | 16 | 15 | 2–3 hop taxonomy, spatial-by-part, supply-chain location, BFS paths, negative missing-edge/disconnected guards |
| `quantitative` | 16 | 15 | Counts, sums, ratios, pct change, explicit `0` vs missing, unit formatting, incompatible-unit rejection |
| `comparison` | 22 | 20 | `>`, `<`, `==`, `min`/`max`, `difference`, `pct_diff`, multi-year, unit compatibility checks, conflict/missing/incomplete-tenure guards |
| `temporal` | 12 | 10 | Year/date lookup, appointment+retirement pairs, before/after ordering, earliest/latest values by `valid_from`, missing-year abstention |
| `negation_polarity` | 12 | 10 | Explicit negative `is_a`/`uses`/`permits`, positive `prohibits`, blocking positive R5 inheritance from negative `is_a` |
| `conflict_ambiguity` | 12 | 10 | Contradictory location & numeric limits, consistency booleans, ambiguous prefixes (`Alpha Cryo`, `NorthBridge`, `Boreal Geothermal Unit`) |
| `missing_insufficient` | 16 | 15 | Absent entities, unmapped budget/cost/warranty attributes, missing year constraints, empty queries, incompatible comparison/pct-diff |
| **Total** | **122** | **110** | — |

## 4. Integrity & Leakage Check Summary

Verified automatically via `python scripts/verify_phase5_1_dataset.py`:
- Schema completeness & evidence ID checks: **122 / 122 valid** (`60` backing facts, `28` unique subjects, `32` predicates).
- Duplicate questions: **0** (`41` distinct 2-word question openers; max repeated expected answer = `2`).
- Entity, document, and question overlap against Phase 1 (`evaluation_dataset.json`), DEV (`360` questions), and Frozen Test (`240` questions): **0** across all 8 overlap checks (`PASSED_ZERO_LEAKAGE`).
