# Phase 6 Research Background & Verified Bibliography (`Part G`)

**Project:** AI-Based Document Question Answering System  
**Target Direction:** Deterministic Document Understanding, Cascaded Rule-Based Extraction, Layout-Aware Provenance, and Confidence Calibration (Zero NLP / Zero RAG / Zero LLMs)

---

## 1. Peer-Reviewed Foundations & Verified Citations

Every reference below has been verified against primary bibliographic records:

1. **Chiticariu, L., Li, Y., & Reiss, F. R. (2013).** *Rule-Based Information Extraction is Dead! Long Live Rule-Based Information Extraction Systems!* Proceedings of the 2013 Conference on Empirical Methods in Natural Language Processing (EMNLP 2013), Seattle, WA, USA (ACL Anthology).  
   - **Relevance:** Establishes the academic and industrial rationale for declarative, compositional rule-based IE (`SystemT`-style algebraic/prioritized stages) over brittle ad-hoc regular expressions, preserving inspectability, determinism, and bounded maintenance cost.

2. **Hobbs, J. R., Appelt, D., Bear, J., Israel, D., Kameyama, M., Stickel, M., & Tyson, M. (1997).** *FASTUS: A Cascaded Finite-State Transducer for Extracting Information from Natural-Language Text.* In E. Roche & Y. Schabes (Eds.), *Finite-State Language Processing*, The MIT Press, 1997.  
   - **Relevance:** Foundational architecture showing how breaking extraction into sequential cascaded finite-state stages (fixed tokens -> noun/verb groups -> phrases -> clause event patterns -> coreference merge) eliminates full-sentence parsing brittleness in deterministic IE.

3. **Sarawagi, S. (2008).** *Information Extraction: Distilling Structured Data from Unstructured Text.* Foundations and Trends® in Databases, Vol. 1, No. 3, pp. 261–377. DOI: `10.1561/1900000003`.  
   - **Relevance:** Systematic taxonomy of rule-based extraction primitives, boundary detection, entity normalization, and table/record schema extraction without generative black boxes.

4. **Chapman, W. W., Bridewell, W., Hanbury, P., Cooper, G. F., & Buchanan, B. G. (2001).** *A Simple Algorithm for Identifying Negated Findings and Diseases in Discharge Summaries (NegEx).* Journal of Biomedical Informatics, Vol. 34, Issue 5, pp. 301–310. DOI: `10.1006/jbin.2001.1029`.  
   - **Relevance:** Demonstrates deterministic pre-/post-trigger negation windowing, pseudo-negation guards, and explicit scope boundaries using curated lexical triggers rather than statistical parsers.

5. **Pfitzmann, B., Auer, C., Dolfi, M., Nassar, A. S., & Staar, P. W. J. (2022).** *DocLayNet: A Large Human-Annotated Dataset for Document-Layout Analysis.* Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD 2022). DOI: `10.1145/3534678.3539043`. *(Preprint: arXiv:2206.01062).*  
   - **Relevance:** Defines the multi-class visual document region taxonomy (`Text`, `Title`, `Section-header`, `Table`, `Picture`, `List-item`, `Caption`, `Page-header`, `Page-footer`, `Formula`) underlying the system's visual classifier.

6. **Zhong, X., Tang, J., & Yepes, A. J. (2019).** *PubLayNet: Largest Dataset Ever for Document Layout Analysis.* Proceedings of the 2019 International Conference on Document Analysis and Recognition (ICDAR 2019). DOI: `10.1109/ICDAR.2019.00166`. *(arXiv:1908.07836).*  
   - **Relevance:** Validates cross-domain layout class transferability used in Phase 2 (`6,351` DocLayNet + `500` PubLayNet crops).

7. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** *Deep Residual Learning for Image Recognition.* Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR 2016). DOI: `10.1109/CVPR.2016.90`.  
   - **Relevance:** Backbone CNN architecture (ResNet-18) used strictly for **visual region layout classification** (not text or semantic QA).

8. **Smock, B., Pesala, R., & Abraham, R. (2022).** *PubTables-1M: Towards Comprehensive Table Extraction from Unstructured Documents.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2022). DOI: `10.1109/CVPR52688.2022.00459`.  
   - **Relevance:** Frames the three-stage decomposition of table extraction (localization -> grid structure/header alignment -> cell-header binding) relevant to deterministic table parsing.

9. **Zadrozny, B., & Elkan, C. (2002).** *Transforming Classifier Scores into Accurate Multiclass Probability Estimates.* Proceedings of the 8th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD 2002). DOI: `10.1145/775047.775151`.  
   - **Relevance:** Introduces empirical histogram binning and isotonic regression for non-parametric probability calibration, replacing arbitrary uncalibrated score multiplication.

10. **Moreau, L., & Missier, P. (Eds.) (2013).** *PROV-DM: The PROV Data Model.* W3C Recommendation, 30 April 2013 (https://www.w3.org/TR/prov-dm/).  
    - **Relevance:** Conceptual Entity–Activity–Agent derivation model motivating traceable fact lineage (`Document -> Region -> Segment -> Clause -> Triple -> Derivation`).

---

## 2. Classification of Proposed Phase 6 Techniques (`Part G` Integrity Rule)

No routine combination of deterministic rules is framed as a novel algorithm without a real, experimentally testable hypothesis:

| Proposed Phase 6 Mechanism | Epistemic Classification | Classical Foundation |
|---|---|---|
| **Cascaded chunk/clause decomposition** (`Clause -> Shallow Chunk -> Passive/Negation -> SPO`) | **Adaptation of established method** | Direct deterministic adaptation of `FASTUS` (Hobbs et al., 1997) & declarative rule layers (Chiticariu et al., 2013). |
| **Windowed pseudo-negation & scope guards** | **Adaptation of established method** | Direct generalization of `NegEx` trigger/termination windows (Chapman et al., 2001) to open engineering/safety prose. |
| **Visual-region-gated extraction dispatch** (`ResNet-18 region -> heading/table/list/prose handler`) | **New system integration** | Connects existing DocLayNet-trained visual regions (Pfitzmann et al., 2022) to rule gating in `app/extractor.py` (currently disconnected). |
| **Structured column/row-span & unit-in-header table parser** | **Established engineering method** | Deterministic spatial/DOM alignment guided by CVPR `PubTables-1M` separation of header-cell bindings (Smock et al., 2022). |
| **Bounded empirical reliability calibration** (binning OCR + rule reliability on DEV) | **Adaptation of established method** | Standard non-parametric score binning / isotonic calibration (Zadrozny & Elkan, 2002) replacing naive `rule * ocr` multiplication. |
| **Cross-sentence anaphora & section-entity binding under abstention constraints** | **Candidate research contribution** *(requires ablation proof)* | Hypotheses that bounding entity carry-over strictly to verified paragraph/section-header scope improves recall without inflating false positives on unseen documents. |
