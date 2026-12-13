"""Generate publication-quality 300-DPI technical figures for the revised IEEE paper."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "docs" / "diagrams"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _box(ax, x, y, w, h, title, subtitle="", fc="#FFFFFF", ec="#1E3A5F", lw=1.4, title_fs=8.8, sub_fs=7.3, title_color="#111827", sub_color="#374151", ls="-"):
    p = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.003,rounding_size=0.014",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3
    )
    ax.add_patch(p)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=sub_fs, color=sub_color, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)
    return p


def _diamond(ax, cx, cy, w, h, label, fc="#FFFBEB", ec="#B45309", lw=1.4, fs=8.0):
    pts = np.array([[cx, cy + h / 2], [cx + w / 2, cy], [cx, cy - h / 2], [cx - w / 2, cy]])
    poly = patches.Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(poly)
    ax.text(cx, cy, label, ha="center", va="center", fontsize=fs, fontweight="bold", color="#78350F", zorder=4)


def _arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.35, ls="-", rad=0.0):
    ax.annotate(
        "",
        xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.25,head_length=0.45",
            color=color, lw=lw, linestyle=ls,
            connectionstyle=f"arc3,rad={rad}" if rad else "arc3,rad=0.0",
        ),
        zorder=2,
    )


def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Outer Interface Band (top / side)
    ui_band = patches.FancyBboxPatch((0.02, 0.865), 0.96, 0.11, boxstyle="round,pad=0.008,rounding_size=0.014", facecolor="#F1F5F9", edgecolor="#64748B", linewidth=1.1, zorder=1)
    ax.add_patch(ui_band)
    ax.text(0.50, 0.945, "FastAPI REST Layer & 8-Workspace Web Platform (Light / Dark Mode, Knowledge Graph SVG, Provenance Inspector)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0F172A")
    ax.text(0.50, 0.895, "Endpoints: /api/upload | /api/ask | /api/ask/suggestions | /api/evidence | /api/search | /api/kb | /api/visual/classify | /api/evaluate", ha="center", va="center", fontsize=7.6, color="#334155")

    # Row 1: Ingestion & Visual/OCR Stack
    _box(ax, 0.025, 0.67, 0.16, 0.13, "Document Input", "TXT, DOCX, Digital PDF,\nScanned PDF, PNG/JPG", fc="#EEF2FF", ec="#3730A3")
    _box(ax, 0.225, 0.67, 0.23, 0.13, "OCR & Visual Layout", "OpenCV Deskew & 2400px Scale\nResNet-18 (5-Cls) + RapidOCR", fc="#F0F9FF", ec="#0369A1")
    _box(ax, 0.495, 0.67, 0.21, 0.13, "DocumentIngestor", "Reading Order, Offsets, BBoxes,\nHeadings, Lists, Tables, KVs", fc="#FFFFFF", ec="#1E3A5F")
    _box(ax, 0.745, 0.67, 0.23, 0.13, "Parallel Evidence Store", "EvidenceRepository\n(All Searchable EvidenceUnits)", fc="#ECFDF5", ec="#047857")

    _arrow(ax, 0.185, 0.735, 0.225, 0.735)
    _arrow(ax, 0.455, 0.735, 0.495, 0.735)
    _arrow(ax, 0.705, 0.735, 0.745, 0.735)

    # Path A & Path B Enclosures
    pa_bg = patches.FancyBboxPatch((0.025, 0.245), 0.455, 0.36, boxstyle="round,pad=0.005,rounding_size=0.014", facecolor="#EFF6FF", edgecolor="#2563EB", linewidth=1.2, zorder=1)
    pb_bg = patches.FancyBboxPatch((0.520, 0.245), 0.455, 0.36, boxstyle="round,pad=0.005,rounding_size=0.014", facecolor="#F0FDF4", edgecolor="#059669", linewidth=1.2, zorder=1)
    ax.add_patch(pa_bg)
    ax.add_patch(pb_bg)
    ax.text(0.252, 0.580, "PATH A: Symbolic Knowledge Graph Reasoning", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1E40AF")
    ax.text(0.748, 0.580, "PATH B: Lexical Search & Extractive QA", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#065F46")

    # Path A Boxes
    _box(ax, 0.045, 0.425, 0.185, 0.115, "Fact Extraction &\nPredicate Registry", "46 Grammar Rules, 73 Preds\nNegation, Alias, Profile/List", fc="#FFFFFF", ec="#2563EB", title_fs=8.0, sub_fs=6.8)
    _box(ax, 0.270, 0.425, 0.190, 0.115, "Knowledge Graph\n(KnowledgeBase)", "SPO Triples, Canonical IDs,\nConflicts, Provenance Links", fc="#FFFFFF", ec="#2563EB", title_fs=8.0, sub_fs=6.8)
    _box(ax, 0.045, 0.270, 0.185, 0.115, "QuestionProcessor\n(Path A)", "20 Symbolic Templates,\nConstraints, Scope Filter", fc="#FFFFFF", ec="#2563EB", title_fs=8.0, sub_fs=6.8)
    _box(ax, 0.270, 0.270, 0.190, 0.115, "Symbolic Reasoning\nEngine", "Forward (R1-R5) & Backward\nChaining, BFS Multi-Hop", fc="#FFFFFF", ec="#2563EB", title_fs=8.0, sub_fs=6.8)

    # Clean orthogonal routed connector from DocumentIngestor -> Fact Extraction
    ax.plot([0.56, 0.56, 0.145, 0.145], [0.67, 0.632, 0.632, 0.548], color="#1D4ED8", lw=1.35, zorder=2)
    _arrow(ax, 0.145, 0.56, 0.145, 0.54, color="#1D4ED8")
    _arrow(ax, 0.230, 0.482, 0.270, 0.482, color="#1D4ED8")
    _arrow(ax, 0.230, 0.327, 0.270, 0.327, color="#1D4ED8")
    _arrow(ax, 0.365, 0.425, 0.365, 0.385, color="#1D4ED8")

    # Path B Boxes
    _box(ax, 0.540, 0.425, 0.195, 0.115, "Question Analyzer", "Interrogatives, Entities,\nIntent, Focus Stems, Cues", fc="#FFFFFF", ec="#059669", title_fs=8.0, sub_fs=6.8)
    _box(ax, 0.765, 0.425, 0.190, 0.115, "Lexical Evidence\nIndex", "Inverted Index, Scoped BM25,\nPhrase/Heading/Table Score", fc="#FFFFFF", ec="#059669", title_fs=8.0, sub_fs=6.8)
    _box(ax, 0.540, 0.270, 0.415, 0.115, "Extractive Evidence Answerer (ExtractiveEvidenceAnswerer)", "Same-Unit Entity+Topic Coherence; Acronym, KV, Table, List, Qty & Date Spans", fc="#FFFFFF", ec="#059669", title_fs=8.0, sub_fs=6.9)

    _arrow(ax, 0.86, 0.67, 0.86, 0.54, color="#047857")
    _arrow(ax, 0.735, 0.482, 0.765, 0.482, color="#047857")
    _arrow(ax, 0.86, 0.425, 0.81, 0.385, color="#047857")
    _arrow(ax, 0.635, 0.425, 0.69, 0.385, color="#047857")

    # Bidirectional provenance link routed through open central gutter (x=0.46 -> 0.50 -> 0.80? No: Parallel Store bottom at x=0.77, y=0.67 <-> Knowledge Graph right/top!)
    ax.plot([0.38, 0.38, 0.77, 0.77], [0.54, 0.648, 0.648, 0.67], color="#64748B", lw=1.1, ls="--", zorder=2)
    ax.text(0.575, 0.650, "Shared doc_id & linked_fact_ids", ha="center", va="center", fontsize=6.9, color="#475569", bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="#CBD5E1"), zorder=4)

    # Bottom Arbitration + Verification + Final Output
    _box(ax, 0.12, 0.035, 0.25, 0.135, "AnswerArbitrator", "5-Tier Priority (KG -> Inferred ->\nExtractive -> Passage -> Abstain)", fc="#FFFBEB", ec="#D97706")
    _box(ax, 0.415, 0.035, 0.24, 0.135, "Provenance Verification\n& Conflict Check", "Source Citations, Locations,\nCross-Path Discrepancy Guard", fc="#FEF3C7", ec="#B45309")
    _box(ax, 0.70, 0.035, 0.24, 0.135, "Final Response /\nSafe Abstention", "Grounded Answer + Trace OR\nExplicit Abstention + Reason", fc="#F8FAFC", ec="#0F172A")

    # Orthogonal lines from Path A & Path B bottom down to AnswerArbitrator
    ax.plot([0.365, 0.365, 0.215, 0.215], [0.270, 0.215, 0.215, 0.178], color="#1D4ED8", lw=1.35, zorder=2)
    _arrow(ax, 0.215, 0.19, 0.215, 0.170, color="#1D4ED8")
    ax.plot([0.745, 0.745, 0.310, 0.310], [0.270, 0.215, 0.215, 0.178], color="#047857", lw=1.35, zorder=2)
    _arrow(ax, 0.310, 0.19, 0.310, 0.170, color="#047857")
    _arrow(ax, 0.37, 0.102, 0.415, 0.102, color="#92400E")
    _arrow(ax, 0.655, 0.102, 0.70, 0.102, color="#0F172A")

    # User Question cleanly routed from UI band via left margin & central channel (non-overlapping)
    ax.plot([0.08, 0.08, 0.012, 0.012, 0.045], [0.865, 0.832, 0.832, 0.327, 0.327], color="#6D28D9", lw=1.25, ls=":", zorder=2)
    _arrow(ax, 0.032, 0.327, 0.045, 0.327, color="#6D28D9", ls=":")
    ax.plot([0.725, 0.725, 0.500, 0.500, 0.540], [0.865, 0.620, 0.620, 0.482, 0.482], color="#6D28D9", lw=1.25, ls=":", zorder=2)
    _arrow(ax, 0.525, 0.482, 0.540, 0.482, color="#6D28D9", ls=":")
    ax.text(0.115, 0.834, "User Query & doc_id", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#5B21B6", bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="#DDD6FE"), zorder=4)

    plt.tight_layout(pad=0.25)
    plt.savefig(OUT_DIR / "fig1_hybrid_architecture.png", dpi=300)
    plt.close(fig)


def make_fig2_qa_workflow() -> None:
    fig, ax = plt.subplots(figsize=(9.5, 7.6), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Step 1-3 Top spine
    _box(ax, 0.33, 0.90, 0.34, 0.075, "1. User Submits Question (+ Optional doc_id)", "FastAPI /api/ask or CLI", fc="#EEF2FF", ec="#3730A3", title_fs=8.4, sub_fs=7.0)
    _box(ax, 0.30, 0.79, 0.40, 0.075, "2. Deterministic Normalization & Question Analysis", "Spelling fold, entity detection, stems, cues, constraints", fc="#FFFFFF", ec="#1E3A5F", title_fs=8.4, sub_fs=7.0)
    _box(ax, 0.30, 0.68, 0.40, 0.075, "3. Question Type, Intent & Scope Classification", "QuestionProcessor (Path A) + QuestionAnalyzer (Path B)", fc="#FFFFFF", ec="#1E3A5F", title_fs=8.4, sub_fs=7.0)

    _arrow(ax, 0.50, 0.90, 0.50, 0.865)
    _arrow(ax, 0.50, 0.79, 0.50, 0.755)
    _arrow(ax, 0.50, 0.68, 0.30, 0.625)
    _arrow(ax, 0.50, 0.68, 0.70, 0.625)

    # Parallel Path A & Path B steps 4-5
    _box(ax, 0.08, 0.54, 0.36, 0.085, "4. Path A: Symbolic KG Reasoning", "Lookup, Backward Chaining, BFS Multi-Hop,\nNegation & Temporal/Unit Constraint Checks", fc="#EFF6FF", ec="#2563EB", title_fs=8.2, sub_fs=6.9)
    _box(ax, 0.56, 0.54, 0.36, 0.085, "5. Path B: Lexical Evidence Retrieval", "Scoped BM25, Phrase/Entity/Heading/Table Match\n+ Extractive Span or Passage Selection", fc="#F0FDF4", ec="#059669", title_fs=8.2, sub_fs=6.9)

    # Step 6 Collect candidates
    _box(ax, 0.28, 0.415, 0.44, 0.075, "6. Collect Path A & Path B Candidates + Provenance", "Triples, heuristic scores, supporting passages, source offsets", fc="#F8FAFC", ec="#475569", title_fs=8.3, sub_fs=6.9)
    _arrow(ax, 0.26, 0.54, 0.40, 0.49)
    _arrow(ax, 0.74, 0.54, 0.60, 0.49)

    # Step 7 Decision Diamond: Arbitration
    _diamond(ax, 0.50, 0.31, 0.34, 0.115, "7. Arbitrator: Valid KG\nor Strong Evidence?", fs=7.8)
    _arrow(ax, 0.50, 0.415, 0.50, 0.368)

    # Right branch NO -> Safe Abstention
    _box(ax, 0.74, 0.265, 0.23, 0.090, "9a. Safe Abstention", "Confidence = 0%, explicit\nabstention reason logged", fc="#FEF2F2", ec="#DC2626", title_fs=8.3, sub_fs=7.0)
    _arrow(ax, 0.67, 0.31, 0.74, 0.31, color="#DC2626")
    ax.text(0.70, 0.328, "No", fontsize=7.6, fontweight="bold", color="#B91C1C")

    # Down branch YES -> Step 8 Provenance & Conflict diamond
    _diamond(ax, 0.50, 0.165, 0.34, 0.105, "8. Provenance Valid &\nNo Cross-Path Clash?", fc="#FEF3C7", ec="#B45309", fs=7.8)
    _arrow(ax, 0.50, 0.252, 0.50, 0.218, color="#047857")
    ax.text(0.515, 0.236, "Yes (P1-P4)", fontsize=7.3, fontweight="bold", color="#047857")

    # Left branch conflict/discrepancy -> Flagged response
    _box(ax, 0.03, 0.12, 0.23, 0.090, "Conflict / Discrepancy\nHandling", "Preserves competing values\nor attaches discrepancy alert", fc="#FFFBEB", ec="#D97706", title_fs=8.0, sub_fs=6.8)
    _arrow(ax, 0.33, 0.165, 0.26, 0.165, color="#B45309")
    ax.text(0.295, 0.183, "Clash", fontsize=7.4, fontweight="bold", color="#92400E")

    # Final Step 9b Supported Answer
    _box(ax, 0.31, 0.012, 0.38, 0.062, "9b. Return Grounded Answer + Full Provenance", "Direct/Inferred/Extractive/Passage answer, sentences, page/section", fc="#ECFDF5", ec="#047857", title_fs=8.3, sub_fs=6.8)
    _arrow(ax, 0.50, 0.112, 0.50, 0.074, color="#047857")
    ax.text(0.515, 0.094, "Pass", fontsize=7.3, fontweight="bold", color="#047857")

    plt.tight_layout(pad=0.25)
    plt.savefig(OUT_DIR / "fig2_qa_workflow.png", dpi=300)
    plt.close(fig)


def make_fig3_kg_provenance() -> None:
    fig, ax = plt.subplots(figsize=(11.2, 5.8), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Top: Source Document & Ingestion
    _box(ax, 0.23, 0.855, 0.54, 0.105, "Source Document (e.g., impulse form.pdf / dev_fellowship.docx)", "doc_id, Pages, Morphological/PDF Bounding Boxes, OCR Confidence", fc="#EEF2FF", ec="#3730A3", title_fs=8.9, sub_fs=7.4)

    # Left: Knowledge Graph Store
    kg_bg = patches.FancyBboxPatch((0.02, 0.24), 0.455, 0.55, boxstyle="round,pad=0.005,rounding_size=0.014", facecolor="#EFF6FF", edgecolor="#2563EB", linewidth=1.2, zorder=1)
    ax.add_patch(kg_bg)
    ax.text(0.247, 0.765, "Structured Knowledge Graph (KnowledgeBase)", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#1E40AF")

    _box(ax, 0.035, 0.61, 0.145, 0.105, "Canonical Entity\nENT0012", "Dr. M.C. Murugesh\n(Alias Index)", fc="#FFFFFF", ec="#1E3A5F", title_fs=7.6, sub_fs=6.6)
    _box(ax, 0.310, 0.61, 0.145, 0.105, "Canonical Entity\nENT0013", "Chief Faculty\nMentor (Role)", fc="#FFFFFF", ec="#1E3A5F", title_fs=7.6, sub_fs=6.6)
    _arrow(ax, 0.180, 0.662, 0.310, 0.662, color="#1D4ED8")
    ax.text(0.245, 0.692, "serves_as\n[F0026]", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#1D4ED8")

    _box(ax, 0.035, 0.44, 0.420, 0.115, "Derived Inference & Conflict-Safe Layer", "Rule R1-R5 Fixpoint: c_inf = 0.90 * min c(premise)\nConflict Index: blocks chained derivations from disputed facts", fc="#FFFFFF", ec="#2563EB", title_fs=7.8, sub_fs=6.9)
    _box(ax, 0.035, 0.27, 0.420, 0.125, "Fact Provenance Metadata (Fact F0026)", "rule_id=EXT_PROFILE_ROLE | ocr_conf=0.88 | conf=0.8274\nlocation='Page 1, Table ...#table_2, Col 3, Row 2'", fc="#F8FAFC", ec="#64748B", title_fs=7.8, sub_fs=6.8)

    # Right: Parallel Evidence Repository
    ev_bg = patches.FancyBboxPatch((0.525, 0.24), 0.455, 0.55, boxstyle="round,pad=0.005,rounding_size=0.014", facecolor="#F0FDF4", edgecolor="#059669", linewidth=1.2, zorder=1)
    ax.add_patch(ev_bg)
    ax.text(0.752, 0.765, "Parallel Evidence Repository (EvidenceRepository)", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#065F46")

    _box(ax, 0.545, 0.625, 0.195, 0.095, "Sentence & Paragraph", "unit_type='sentence'\nchar_start/end + bbox", fc="#FFFFFF", ec="#059669", title_fs=7.7, sub_fs=6.7)
    _box(ax, 0.765, 0.625, 0.195, 0.095, "Heading & Key-Value", "parent_heading\nkey_label / value_text", fc="#FFFFFF", ec="#059669", title_fs=7.7, sub_fs=6.7)
    _box(ax, 0.545, 0.475, 0.195, 0.105, "Table Header & Row", "col_headers + cell_values\nrow_index & table_id", fc="#FFFFFF", ec="#059669", title_fs=7.7, sub_fs=6.7)
    _box(ax, 0.765, 0.475, 0.195, 0.105, "Contextual List", "lead_in_context +\nconsolidated items", fc="#FFFFFF", ec="#059669", title_fs=7.7, sub_fs=6.7)
    _box(ax, 0.545, 0.27, 0.415, 0.15, "Searchable Even Without Extraction Rules", "Unmatched eligibility, deadlines & association sentences stay\nindexed in LexicalEvidenceIndex with linked_fact_ids=[]", fc="#ECFDF5", ec="#047857", title_fs=7.9, sub_fs=6.9)

    # Bottom shared Provenance Bridge
    _box(ax, 0.12, 0.04, 0.76, 0.13, "Shared Bidirectional Provenance & Traceability Layer", "Common Keys: doc_id | page_number | section_title | location_label | ocr_confidence | linked_fact_ids\nSupports Path A + Path B Evidence Inspection, Cross-Path Discrepancy Detection & Synchronized Deletion", fc="#FFFBEB", ec="#D97706", title_fs=8.8, sub_fs=7.3)

    _arrow(ax, 0.36, 0.855, 0.25, 0.795, color="#1E3A5F")
    _arrow(ax, 0.64, 0.855, 0.75, 0.795, color="#047857")
    ax.annotate("", xy=(0.545, 0.33), xytext=(0.455, 0.33), arrowprops=dict(arrowstyle="<->", color="#D97706", lw=1.6), zorder=4)
    ax.text(0.500, 0.375, "linked_fact_ids", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#92400E", bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="#FDE68A"), zorder=5)
    _arrow(ax, 0.25, 0.24, 0.33, 0.17, color="#2563EB")
    _arrow(ax, 0.75, 0.24, 0.67, 0.17, color="#059669")

    plt.tight_layout(pad=0.25)
    plt.savefig(OUT_DIR / "fig3_kg_evidence_provenance.png", dpi=300)
    plt.close(fig)


def make_fig4_evaluation() -> None:
    eval_data = json.loads((PROJECT_ROOT / "docs" / "REFRAME_EVALUATION_RESULTS.json").read_text(encoding="utf-8"))
    resnet_cfg = json.loads((PROJECT_ROOT / "models" / "resnet18_config.json").read_text(encoding="utf-8"))

    dev_m = eval_data["dev"]["metrics"]
    frz_m = eval_data["frozen_holdout"]["metrics"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=300, gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    # Panel (a): Reframe R4 DEV vs Frozen Holdout
    cats = ["Path A Only\nAccuracy", "Dual-Path\nHybrid Acc.", "Retrieval\nRecall@5", "Evidence\nValidity", "Abstention\nRecall", "Unsupported\nAnswer Rate"]
    dev_vals = [
        dev_m["path_a_only_accuracy"] * 100,
        dev_m["hybrid_answer_accuracy"] * 100,
        dev_m["evidence_retrieval_recall_at_5"] * 100,
        dev_m["evidence_validity"] * 100,
        dev_m["abstention_recall"] * 100,
        dev_m["unsupported_answer_rate"] * 100,
    ]
    frz_vals = [
        frz_m["path_a_only_accuracy"] * 100,
        frz_m["hybrid_answer_accuracy"] * 100,
        frz_m["evidence_retrieval_recall_at_5"] * 100,
        frz_m["evidence_validity"] * 100,
        frz_m["abstention_recall"] * 100,
        frz_m["unsupported_answer_rate"] * 100,
    ]
    x = np.arange(len(cats)) * 1.15
    w = 0.36
    b1 = ax1.bar(x - w / 2 - 0.02, dev_vals, w, label="DEV Split (N=16)", color="#1E3A5F")
    b2 = ax1.bar(x + w / 2 + 0.02, frz_vals, w, label="Frozen Holdout (N=16)", color="#059669")
    for idx, bar in enumerate(list(b1)):
        h = bar.get_height()
        lbl = f"{int(round(h))}%" if abs(h - round(h)) < 1e-6 else f"{h:.2f}%"
        ax1.text(bar.get_x() + bar.get_width() / 2 - 0.015, h + 1.8, lbl, ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#111827")
    for idx, bar in enumerate(list(b2)):
        h = bar.get_height()
        lbl = f"{int(round(h))}%" if abs(h - round(h)) < 1e-6 else f"{h:.2f}%"
        ax1.text(bar.get_x() + bar.get_width() / 2 + 0.015, h + 1.8, lbl, ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#065F46")

    ax1.set_ylim(0, 124)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.6)
    ax1.set_ylabel("Percentage (%)", fontsize=8.5)
    ax1.set_title("(a) Path A Only vs. Dual-Path Hybrid Evaluation", fontsize=9.2, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=7.9, loc="upper right", ncol=2)

    # Panel (b): ResNet-18 Held-Out Test Per-Class F1
    per_cls = resnet_cfg["test_metrics"]["per_class"]
    cls_names = ["Figure /\nImage", "Table", "List /\nStructured", "Paragraph /\nText", "Heading /\nTitle"]
    f1_scores = [
        per_cls["Figure / Image"]["f1"],
        per_cls["Table"]["f1"],
        per_cls["List / Structured Block"]["f1"],
        per_cls["Paragraph / Text"]["f1"],
        per_cls["Heading / Title"]["f1"],
    ]
    y = np.arange(len(cls_names))
    bars = ax2.barh(y, f1_scores, height=0.55, color=["#2563EB", "#2563EB", "#475569", "#475569", "#64748B"])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.16)
    ax2.set_yticks(y)
    ax2.set_yticklabels(cls_names, fontsize=7.8)
    ax2.set_xlabel("F1-Score (Held-Out Test = 154 Crops)", fontsize=8.3)
    ax2.set_title("(b) ResNet-18 Visual Layout Per-Class F1 (Macro = 0.870)", fontsize=9.0, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar in bars:
        val = bar.get_width()
        ax2.text(val + 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#111827")

    plt.tight_layout(pad=0.8)
    plt.savefig(OUT_DIR / "fig4_reframe_evaluation.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_qa_workflow()
    make_fig3_kg_provenance()
    make_fig4_evaluation()
    print("GENERATED_FIGURES_IN:", OUT_DIR)
