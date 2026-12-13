# Final Project Demonstration Guide

**System:** AI-Based Document Question Answering System Using Hybrid Symbolic Reasoning and Visual Document Understanding  
**Author:** Shivam Gupta (`25ETAI410138`, Faculty of Engineering & Technology, B.Tech., Ramaiah University of Applied Sciences, Bengaluru, India)

---

## 1. Prerequisites & Installation

- **Python:** Python `3.10+` (verified on Python `3.14`, Windows CPU; `CUDA` remains untested).
- **Install dependencies:**
  ```bash
  cd Symbolic_Document_QA_Project
  pip install -r requirements.txt
  ```
- **Model Checkpoint:** Ensure `models/resnet18_doclaynet.pt` and `models/resnet18_config.json` are present (loaded automatically on startup).

---

## 2. Starting the Application

1. **Start the FastAPI Backend & Frontend Server:**
   ```bash
   python -m uvicorn app.main:app --host 127.0.0.1 --port 8097
   ```
   Wait until Uvicorn prints `Application startup complete.` (`Loaded trained ResNet-18 checkpoint on device 'cpu'`).
2. **Open the Web Interface:**
   Visit **`http://127.0.0.1:8097`** in Chrome/Edge/Firefox (or the live Railway URL `https://symbolic-dqa-production.up.railway.app/`). The FastAPI app serves `frontend/index.html`, `styles.css`, `app.js`, and `explorer3d.js` directly across **9 workspaces**: **Overview**, **Documents**, **Knowledge Base**, **Ask Questions**, **Reasoning Explorer**, **Visual Analysis**, **Evaluation**, **System Information**, and **`09 3D Explorer`**.
3. **Optional CLI Query Mode:**
   ```bash
   python -m app.cli --file data/sample_university_profile.txt --question "Which equipment is used by the laboratory belonging to Aster University?"
   ```

---

## 3. Recommended Live 12-Step Academic Demonstration Sequence

### Step 1 — Upload a Digital Document (`Documents` Tab)
- Click **Overview -> Load Clean University Sample** (`data/sample_university_profile.txt`) OR go to **Documents -> Upload** and select `data/sample_university_profile.txt` with `Append = false`.
- **Expected Result:** Upload notice reports `22` extracted facts, `14` forward-chained inferred facts (`36` total KB triples, `24` entities, `0` conflicts).

### Step 2 — Inspect Extracted Triples & Knowledge Graph (`Knowledge Base` Tab)
- Open **Knowledge Base**. Point out the extracted Subject-Predicate-Object table (`rule_id`, `doc_id`, `location`, heuristic `confidence`) and click nodes on the SVG Knowledge Graph to inspect adjacency relations (`extract` solid edges vs. `inferred` dashed edges).

### Step 3 — Ask a Direct Question (`Ask Questions` Tab)
- Enter: `Where is Aster University located?`
- **Expected Output:**
  - Status: `Directly supported`, Answer: `Bengaluru.`
  - `answer_state`: `fully_answerable`, heuristic `Confidence`: visible (`e.g. 95% (heuristic)`).
  - Source excerpt & provenance card (`sample_university_profile.txt`, paragraph/sentence citation).

### Step 4 — Demonstrate Evidence Follow-Up
- Click **Show Evidence** (or submit `What evidence supports this answer?`).
- **Expected Output:** Displays the exact triple `[fact_id] (Aster University, located_in, Bengaluru)` with sentence text and location coordinate.

### Step 5 — Ask a Multi-Hop Question
- Enter: `Which equipment is used by the laboratory belonging to Aster University?`
- **Expected Output:**
  - Status: `Multi-hop derived`, Answer: `Industrial Robotic Arms, High-Speed Vision Camera, Force-Torque Sensors.`
  - Note supporting inferred & premise triples (`is_part_of` -> `uses`) and bounded heuristic confidence (`<= 0.90 * min premise`).

### Step 6 — Inspect Forward & Backward Traces (`Reasoning Explorer` Tab)
- Return to **Reasoning Explorer**.
- Review the `R1`–`R5` symbolic inference rules table and materialized premise-to-conclusion derivations (`[F...] ∧ [F...] ⇒ INF...`).
- Run a live trace query in the **Live Question Trace** box to show step-by-step `Backward Rule Decomposition` / `Multi-Hop BFS`.

### Step 6b — Demonstrate Path B Evidence Retrieval (`Ask Questions` Tab)
- Upload an unseen formatted document (or test `dev_fellowship.docx` / `impulse form.pdf`) and ask a question covered by prose/lists outside Path A's 52 triple rules (e.g., `"Which university is associated with IMPULSE?"` or eligibility criteria).
- Observe the answer returning cleanly via `answer_source: evidence_repository` (`Path B` scoped BM25 + `ExtractiveEvidenceAnswerer`), and click **Show Evidence** to verify source sentence/paragraph coordinates.
- Toggle the top-right **Light / Dark Mode** header switcher to demonstrate persistent dark theming across charts, tables, and SVG knowledge graphs.

### Step 7 — Upload Contradictory Document (Conflict Detection)
- Return to **Overview -> Load Conflict Sample** (`data/sample_conflict_doc.txt`) OR upload it under **Documents** with **`Append = true`** (`merge` into active KB).
- **Expected Output:** Overview telemetry updates `conflict_count` (`>= 1`). Any transitive child inference depending on the disputed fact is automatically suppressed by the conflict-safe engine.

### Step 8 — Show Conflict Detection & Safe Refusal (`Ask Questions` Tab)
- Query the conflicted entity/attribute (e.g., location dispute from `sample_conflict_doc.txt`).
- **Expected Output:**
  - Status badge: `Conflicting evidence` (`answer_state: conflicting`, `abstention_reason: conflicting_evidence`, `Confidence: 0% (heuristic)`).
  - Direct answer states both competing values without picking one; orange **Conflict Detected** cards list competing sources explicitly.

### Step 9 — Upload Table DOCX / Scanned Image (Multimodal Demo)
- Go to **Documents -> Upload**, upload `docs/sample_university_scanned.png` (or any DOCX/PDF with tables) with `ResNet-18 Layout` & `RapidOCR` checked (`Append = false`).
- Open **Visual Analysis** to upload `docs/sample_university_scanned.png` and show live bounding-box classifications (`Paragraph/Text`, `Figure/Image`, `Table`), per-class probability bars, and CPU inference latency (`~40–60 ms` per crop).

### Step 10 — Demonstrate Unanswerable Safe Abstention & Document Deletion
- Ask: `Who is the Chief Financial Officer of Aster University?`
- **Expected Output:** `Status: Abstained (Insufficient Evidence)`, `answer_state: insufficient_evidence`, `abstention_reason: missing_predicate`, `Confidence: 0%`, zero hallucinated claims.
- In **Documents**, click **Delete** on the conflicting document (`DELETE /api/documents/{doc_id}`), then re-ask the resolved question to show dynamic contradiction cleanup and inference restoration.

### Step 11 — Unified Cross-Document Knowledge Graph & `09 3D Explorer`
- Upload two or more connected documents sequentially with **`Append to existing collection`** checked (e.g., `Doc A`: `"Controller X manages Motor Y"`, `Doc B`: `"Motor Y is installed in Robotic System Z"`, `Doc C`: `"Robotic System Z uses Sensor W"`).
- Open **`09 3D Explorer`** to inspect the interactive Three.js 3D force-directed graph linking shared cross-document bridge entities (`Motor Y`, `Robotic System Z`).
- Demonstrate orbiting/zooming/dragging nodes, toggling **`Show Document Nodes`** and **`2D / Card Mode`** (mobile fallback), and running **`BFS Path Source Entity`** (`Controller X` $\rightarrow$ `Sensor W`) to highlight the 3-document yellow shortest path and hop sequence.
- Open the **`Matches`** inspector tab to show ambiguous candidate quarantine (`possible_matches` such as `Sensor W` vs.\ `Sensor W1` kept unmerged pending human **Confirm Merge** / **Keep Separate**), and open the **`Integrity`** tab to verify `12/12` checks pass (`0` structural errors).

### Step 12 — Coordinate-Accurate Click-to-Source Document Navigation
- Click any node, edge, BFS path hop (`Open Hop Source`), KB table row (`Open Source`), or `Ask Questions` evidence card (`Open Source`).
- **Expected Result:** `#sourceViewerModal` opens at the exact original location—streaming `/api/documents/{doc_id}/page/{page_num}` with visual PDF/OCR highlight boxes for multi-page scans/PDFs, scrolling cleanly to highlighted `[char_start..char_end]` spans for `.txt`/`.docx`, and showing disclosed precision (`exact_coordinates` / `page_match` / `text_match`) alongside cross-document Document-Centric context. See [`../3D_KNOWLEDGE_GRAPH_USER_GUIDE.md`](../3D_KNOWLEDGE_GRAPH_USER_GUIDE.md).

---

## 4. Troubleshooting

- **Port 8097 Already In Use:** Change `--port 8098`.
- **OCR / Model Initialization Delay on First Request:** ResNet-18 (`~45 MB`) and RapidOCR ONNX models load lazily/at startup (`~2–5s` once per process).
- **CUDA Shows False:** Expected in CPU-only PyTorch environments (`torch.cuda.is_available() == False`); system runs deterministically on `cpu`.
- **Scanned Image Missing Text:** Ensure text height $\ge 18\text{ px}$ and OCR threshold (`0.55`) is met; sub-threshold lines are intentionally quarantined rather than risked as false facts.
