# Symbolic Reasoning Algorithms and Complexity Analysis

## 1. Knowledge Representation
The Knowledge Base is modeled as a finite labeled directed multigraph $G = (V, E, \mathcal{P})$ where:
- $V$ is the set of canonicalized entity nodes (`entity_display`).
- $\mathcal{P} = \{\text{is\_a}, \text{located\_in}, \text{has}, \text{uses}, \text{supports}, \text{provides}, \text{founded\_in}, \text{created\_by}, \text{is\_part\_of}\}$.
- $E \subseteq V \times \mathcal{P} \times V$ is the set of stored `Fact` triples $(s, p, o)$, each carrying provenance $(d, \ell, r, \tau, \Pi)$ representing document ID $d$, document location $\ell$, rule ID $r$, fact type $\tau \in \{\text{extracted}, \text{inferred}\}$, and premise IDs $\Pi$.

Adjacency maps `outgoing[s]` and `incoming[o]` store incident fact IDs for $O(1)$ neighborhood lookup.

## 2. Forward Chaining (Fixpoint Materialization)
Forward chaining iteratively applies inference rules $R_1 \dots R_5$ until no new triple can be added to $E$:

- **$R_1$ (Transitive `is_a`):** $(A, \text{is\_a}, B) \land (B, \text{is\_a}, C) \Rightarrow (A, \text{is\_a}, C)$
- **$R_2$ (Transitive `is_part_of`):** $(A, \text{is\_part\_of}, B) \land (B, \text{is\_part\_of}, C) \Rightarrow (A, \text{is\_part\_of}, C)$
- **$R_3$ (Spatial Inheritance via Part-Whole):** $(A, \text{is\_part\_of}, B) \land (B, \text{located\_in}, L) \Rightarrow (A, \text{located\_in}, L)$
- **$R_4$ (Transitive `located_in`):** $(A, \text{located\_in}, B) \land (B, \text{located\_in}, C) \Rightarrow (A, \text{located\_in}, C)$
- **$R_5$ (Taxonomic Capability Inheritance):** $(A, \text{is\_a}, B) \land (B, p, X) \Rightarrow (A, p, X)$ for $p \in \{\text{uses}, \text{supports}, \text{provides}\}$

```text
Algorithm FORWARD_CHAIN(KB, Rules, max_iterations):
  derived <- []
  for iter in 1..max_iterations:
    added_this_round <- []
    for rule in Rules:
      for candidate_fact in rule.evaluate(KB):
        if candidate_fact.triple_key() not in KB.triple_index:
          KB.add_fact(candidate_fact)   // fact_type="inferred", premise_ids=[f1.id, f2.id]
          added_this_round.append(candidate_fact)
    if added_this_round is empty:
      break
    derived.extend(added_this_round)
  return derived
```
**Complexity:** Let $|E|$ be the number of triples and $k_{\text{out}}$ be the average out-degree per predicate. One round over join rules takes $O(|E| \cdot k_{\text{out}})$ time; bounded by `max_iterations` ($I_{\max} = 10$), worst-case total time is $O(I_{\max} \cdot |E| \cdot k_{\text{out}})$ and space is $O(|E| + |V|)$.

## 3. Backward Chaining (Goal-Driven Proof Search)
Given a query goal $g = (s, p, o?)$:
```text
Algorithm BACKWARD_CHAIN(KB, s, p, o?, depth, max_depth, visited):
  if (s, p, o?) in visited or depth > max_depth:
    return []
  visited.add((s, p, o?))

  if conflicts(s, p) is non-empty:
    return ConflictOutcome

  direct <- KB.query_facts(subject=s, predicate=p, object=o?)
  if direct is non-empty:
    return direct

  results <- []
  for (rule_id, p1, p2) in DECOMPOSITIONS[p]:
    for f1 in KB.query_facts(subject=s, predicate=p1):
      sub_matches <- BACKWARD_CHAIN(KB, f1.object, p2, o?, depth + 1, max_depth, visited)
      for f2 in sub_matches:
        inferred <- MAKE_INFERRED(s, p, f2.object, rule_id, f1, f2)
        results.append(inferred)
  return results
```
**Complexity:** With cycle guard `visited` over $(V \times \mathcal{P} \times (V \cup \{\bot\}))$ and bounded depth $d_{\max} = 4$, each distinct subgoal is expanded at most once: $O(|E| \cdot d_{\max})$ worst-case traversal per query.

## 4. Breadth-First Graph Traversal & Multi-Hop Chains
- **Connectivity (`find_connection_paths`):** Standard BFS over undirected projection of $G$ (tracking edge direction `out` vs `in`), stopping at the shortest path depth up to `max_depth = 4`. Time complexity: $O(|V| + |E|)$.
- **Multi-hop Compositional Chain (`traverse_multihop_chain`):** Evaluates a sequence of hop specifications $[(P_1, \text{dir}_1, \phi_1), \dots, (P_m, \text{dir}_m, \phi_m)]$ starting from anchor entity $v_0$, filtering candidate entities via label substring or `is_a` class membership $\phi_i$. Time complexity: $O(\sum_{i=1}^{m} |F_i| \cdot \bar{d})$ where $|F_i|$ is frontier size at hop $i$.

## 5. Cross-Document Entity Resolution, BFS Exploration & Click-to-Source Resolution (`app/knowledge_base.py`, `app/graph_analytics.py`)
- **Two-Stage Entity Canonicalization:**
  1. **Safe Auto-Normalization (`normalize_entity_surface`):** Collapses extra whitespace, hyphen/punctuation spacing (`Controller-X` $\rightarrow$ `Controller X`), and case deterministically into canonical IDs (`ENT0001..`).
  2. **Uncertain Similarity Guard (`possible_matches`):** Candidate pairs sharing high lexical overlap without exact identity—distinct numeric/version suffixes (`Sensor W` vs.\ `Sensor W1`), singular/plural institutional heads (`Delta Robotics` vs.\ `Delta Robotic`), or shared token prefixes—are **never auto-merged**; they are queued in `possible_matches` (`status="pending"`) for explicit `/api/kg/entity-match/{confirm|reject}` review.
- **Cross-Document Shortest-Path BFS (`GraphAnalytics.bfs_explore`):** Explores undirected projections of active triples up to `max_depth` ($\le 6$), recording `visited_order`, `queue_trace`, shortest hop sequences (`traversed_edges`), distinct `docs_spanned`, and `is_cross_document`. Time complexity: $O(|V| + |E|)$.
- **12-Invariant Graph Integrity Audit (`GraphAnalytics.get_graph_integrity_report`):** Verifies `0` orphan facts, `0` edges without evidence, `0` missing source references, `0` broken document IDs, `0` invalid page bounds, `0` duplicate canonical triples, and surfaces disconnected components and competing `ConflictRecord`s in $O(|V| + |E| + |C|)$.
- **Coordinate-Hierarchical Source Locator (`GraphAnalytics.get_source_navigation_payload`):** Resolves clicked `fact_id` or `entity_ref` provenance cleanly down to `(doc_id, page_number, segment_id, char_start, char_end, bbox, pdf_highlight_rects, precision_level)` without altering original text.
