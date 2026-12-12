"""Generate publication-quality 300-DPI IEEE paper figures for Phase 6.4."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIAG_DIR = PROJECT_ROOT / "docs" / "diagrams"
DIAG_DIR.mkdir(parents=True, exist_ok=True)


def build_architecture_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(11.5, 4.6), dpi=300)
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def draw_box(x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str) -> None:
        box = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            linewidth=1.35, edgecolor=ec, facecolor=fc,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#111827")
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=7.1, color="#374151")

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#334155"))

    # Top row: Document Ingestion -> Layout/OCR -> Tables & Sections -> Extractor -> Entity & KG
    draw_box(0.20, 2.75, 1.85, 1.35, "1. Document Input", "TXT, DOCX, PDF,\nPNG/JPG/TIFF Scans", "#EFF6FF", "#1D4ED8")
    draw_box(2.40, 2.75, 2.05, 1.35, "2. Layout & OCR", "ResNet-18 (5 Classes)\nOpenCV + RapidOCR\nDeskew & Quiet Border", "#F0FDF4", "#15803D")
    draw_box(4.80, 2.75, 2.00, 1.35, "3. Table & Section", "Header Dedup, OCR Table\nRecovery & Section Scope\n(Min OCR Conf >= 0.55)", "#F0FDF4", "#15803D")
    draw_box(7.15, 2.75, 1.95, 1.35, "4. Rule Extractor", "Clause Normalisation,\nActive/Passive, Negation,\nQuant/Temporal Triples", "#FEFCE8", "#A16207")
    draw_box(9.45, 2.75, 1.85, 1.35, "5. Knowledge Graph", "Canonical Entities,\nAlias Quarantine,\nConflict Indexing", "#FEFCE8", "#A16207")

    arrow(2.11, 3.42, 2.34, 3.42)
    arrow(4.51, 3.42, 4.74, 3.42)
    arrow(6.86, 3.42, 7.09, 3.42)
    arrow(9.16, 3.42, 9.39, 3.42)

    # Bottom row (Right to Left flow from KG -> Reasoning -> Question Parser -> AnswerGen -> UI/API)
    draw_box(9.45, 0.55, 1.85, 1.35, "6. Conflict Detection", "Functional & Polarity\nConflicts; Preserves\nCompeting Evidence", "#FEF2F2", "#B91C1C")
    draw_box(7.15, 0.55, 1.95, 1.35, "7. Symbolic Reasoning", "Conflict-Safe Forward,\nBackward (Side-Effect Free)\n& BFS Multi-Hop", "#F5F3FF", "#6D28D9")
    draw_box(4.80, 0.55, 2.00, 1.35, "8. Question Parser", "Deterministic Templates,\nPredicate Registry &\nConstraint Extraction", "#F5F3FF", "#6D28D9")
    draw_box(2.40, 0.55, 2.05, 1.35, "9. Answer Generator", "Grounded Replies, Safe\nAbstention & Heuristic\nCertainty Bounds", "#FFF7ED", "#C2410C")
    draw_box(0.20, 0.55, 1.85, 1.35, "10. FastAPI & UI", "Provenance Spans,\nReasoning Explorer &\nAudit Transparency", "#EFF6FF", "#1D4ED8")

    arrow(10.37, 2.69, 10.37, 1.96)
    arrow(9.39, 1.22, 9.16, 1.22)
    arrow(7.09, 1.22, 6.86, 1.22)
    arrow(4.74, 1.22, 4.51, 1.22)
    arrow(2.34, 1.22, 2.11, 1.22)

    ax.text(5.75, 4.38, "Hybrid Visual Layout & Symbolic Document Question Answering Pipeline (Zero NLP / Zero RAG)",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color="#0F172A")

    out = DIAG_DIR / "fig1_final_architecture.png"
    plt.tight_layout(pad=0.35)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def build_evaluation_figure() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1), dpi=300)

    # Panel A: Phase 1 vs Phase 3 Scanned Document Benchmark (N=20)
    metrics_a = ["CER\n(lower better)", "WER\n(lower better)", "Extraction\nF1", "Scanned QA\nAccuracy"]
    p1_vals = [0.2643, 0.2817, 0.7368, 0.5500]
    p3_vals = [0.0755, 0.0753, 0.8780, 0.8000]
    x_a = range(len(metrics_a))
    w = 0.35

    b1 = ax1.bar([i - w / 2 for i in x_a], p1_vals, width=w, label="Phase 1 Scan Baseline", color="#94A3B8", edgecolor="#475569")
    b2 = ax1.bar([i + w / 2 for i in x_a], p3_vals, width=w, label="Phase 3 Integrated OCR", color="#2563EB", edgecolor="#1E40AF")
    ax1.set_xticks(list(x_a))
    ax1.set_xticklabels(metrics_a, fontsize=8.2)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Score / Error Rate", fontsize=8.5)
    ax1.set_title("(a) Scanned Benchmark Improvements (N = 20)", fontsize=9.2, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.legend(fontsize=7.6, loc="upper left")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.4f}" if val < 0.5 else f"{val*100:.1f}%",
                     ha="center", va="bottom", fontsize=6.5, color="#0F172A")

    # Panel B: Longitudinal Phase 6.1 -> 6.3 Benchmark Progression (%)
    metrics_b = ["DEV Scoped\n(360)", "DEV Global\n(360)", "Strict Gold\nDirect (212)", "Strict Gold\nFamily (212)", "Frozen Scoped\n(240 Holdout)"]
    p61_vals = [82.50, 81.11, 78.77, 80.19, 63.33]
    p63_vals = [82.78, 81.67, 79.72, 81.60, 63.33]
    x_b = range(len(metrics_b))

    c1 = ax2.bar([i - w / 2 for i in x_b], p61_vals, width=w, label="Phase 6.1 Baseline", color="#CBD5E1", edgecolor="#64748B")
    c2 = ax2.bar([i + w / 2 for i in x_b], p63_vals, width=w, label="Phase 6.3 Final (0 ConfInf)", color="#0F766E", edgecolor="#115E59")
    ax2.set_xticks(list(x_b))
    ax2.set_xticklabels(metrics_b, fontsize=7.8)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Accuracy / Recovery (%)", fontsize=8.5)
    ax2.set_title("(b) Longitudinal DEV & Frozen Holdout Results (%)", fontsize=9.2, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.legend(fontsize=7.6, loc="upper right")
    for bars in (c1, c2):
        for bar in bars:
            val = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.8, color="#0F172A")

    out = DIAG_DIR / "fig2_evaluation_summary.png"
    plt.tight_layout(pad=0.6)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    p1 = build_architecture_diagram()
    p2 = build_evaluation_figure()
    print("Generated:", p1, p2)
