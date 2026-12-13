# Interactive 3D Knowledge Graph Explorer — User Guide

---

## 1. Local Startup & Navigation

1. **Start the application locally:**
   ```bash
   python -m uvicorn app.main:app --host 127.0.0.1 --port 8097
   ```
   Open **`http://127.0.0.1:8097/`** in a modern browser.
2. **Navigate to the 3D Explorer:**
   - Click **`09 3D Explorer`** in the left navigation sidebar (or top mobile navigation bar).

---

## 2. Uploading Multiple Connected Documents

1. Go to **`02 Documents`**.
2. Choose your first document (`.txt`, `.docx`, `.pdf`, or scanned image) with **Append to existing collection** unchecked (or checked to add onto existing documents), then click **`Ingest Document`**.
3. Check **`Append to existing collection`** before uploading each additional document (`Document B`, `Document C`, etc.).
4. Open **`09 3D Explorer`** (or click **`Refresh Graph`**) to inspect the unified cross-document graph.

---

## 3. 3D Graph Controls & Visualization Legend

- **Rotate:** Left-click and drag anywhere on the 3D viewport background.
- **Pan:** Right-click (or `Shift` + Left-click) and drag.
- **Zoom:** Mouse wheel scroll, or use the **`+`** / **`−`** buttons in the panel header.
- **Reposition Nodes:** Left-click directly on a node sphere and drag it in 3D space.
- **Reset Camera / Pause Physics:** Use **`Reset Camera`** and **`Pause Physics`** / **`Resume Physics`**.
- **Document Nodes & Labels:** Toggle **`Show Document Nodes`** to anchor document hubs in 3D space, or **`Show 3D Labels`** to toggle sprite labels.
- **Mobile / Accessible View:** Click **`2D / Card Mode`** to switch between WebGL 3D and responsive entity/edge cards on small screens.

---

## 4. Searching, Filtering & Highlighting Cross-Document Paths

1. **Search an Entity, Alias, Document, or Fact:**
   - Type in **`Search entity, alias, document, or fact...`** and click **`Find & Focus`**.
   - The 3D camera animates toward the matched entity, highlights it, and loads its full provenance in the **Selection** inspector.
2. **Filter Subgraphs:**
   - Use **All Documents**, **All Entity Types**, **All Relationships**, and **Max Nodes** (`60` / `120` / `250` / `<=500`) to isolate any region before rendering.
3. **Highlight a Shortest Cross-Document Path (BFS):**
   - Enter **`BFS Path Source Entity`** (e.g., `Controller X`) and **`Target Entity`** (e.g., `Sensor W`), choose depth (`2`, `4`, `6`), and click **`Highlight Path`**.
   - Discovered shortest path edges light up in bright yellow inside the 3D scene and list step-by-step hops (`Hop 1`, `Hop 2`, `Hop 3`) in the right panel.

---

## 5. Click-to-Source Document Navigation

- **Click any Entity Node:** Displays entity ID, type, aliases, mentioning documents (`Open Document` buttons), connected relationships, and all supporting passages (`Open Exact Source` buttons).
- **Click any Relationship Edge or Path Hop:** Displays supporting triple, canonical vs. original wording, rule ID, confidence, conflicts (if any), and **`Open Source Location`** / **`Open Hop Source`** buttons.
- **Click `Open Source` / `Open Exact Source`:** Launches the **Original Document Source Viewer** modal (`#sourceViewerModal`), automatically navigating to the exact **Page** (for multi-page PDFs with highlighted bounding-box overlays, or OCR region boxes on scanned images) and highlighting/scrolling to the exact **character span** inside extracted text alongside Document-Centric context.
- **Review Uncertain Matches:** Open the **`Matches`** inspector tab to **Confirm Merge** or **Keep Separate** for similar candidate pairs without risking automatic mis-merges.
