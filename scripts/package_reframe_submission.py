"""Build Overleaf and Final Project Submission archives for Dual-Path Hybrid + Cross-Doc 3D DQA."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUBMISSION_DIR = PROJECT_ROOT / "submission"
SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_overleaf_zip() -> Path:
    out_zip = SUBMISSION_DIR / "IEEE_PAPER_OVERLEAF.zip"
    figs = [
        "fig1_hybrid_architecture.png",
        "fig2_qa_workflow.png",
        "fig3_kg_evidence_provenance.png",
        "fig4_reframe_evaluation.png",
    ]
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(PROJECT_ROOT / "docs" / "FINAL_IEEE_PAPER.tex", "FINAL_IEEE_PAPER.tex")
        zf.write(PROJECT_ROOT / "docs" / "FINAL_IEEE_REFERENCES.bib", "FINAL_IEEE_REFERENCES.bib")
        for fname in figs:
            zf.write(PROJECT_ROOT / "docs" / "diagrams" / fname, f"figures/{fname}")
    with zipfile.ZipFile(out_zip, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt entry in Overleaf ZIP: {bad}"
    return out_zip


def build_submission_zip() -> Path:
    out_zip = SUBMISSION_DIR / "FINAL_PROJECT_SUBMISSION.zip"
    root_prefix = "Symbolic_Document_QA_Project"

    figs = [
        "fig1_hybrid_architecture.png",
        "fig2_qa_workflow.png",
        "fig3_kg_evidence_provenance.png",
        "fig4_reframe_evaluation.png",
    ]

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        def add_file(src: Path, rel_override: str | None = None) -> None:
            rel = rel_override if rel_override is not None else src.relative_to(PROJECT_ROOT).as_posix()
            zf.write(src, f"{root_prefix}/{rel}")

        # Root metadata, architecture/design/user guides, and container specs
        add_file(PROJECT_ROOT / "README.md")
        add_file(PROJECT_ROOT / "requirements.txt")
        for opt_name in (
            "Dockerfile",
            ".dockerignore",
            "UNIFIED_KNOWLEDGE_GRAPH_ARCHITECTURE.md",
            "ENTITY_RESOLUTION_DESIGN.md",
            "CROSS_DOCUMENT_PROVENANCE_DESIGN.md",
            "3D_KNOWLEDGE_GRAPH_USER_GUIDE.md",
            "GRAPH_INTEGRITY_REPORT.md",
            "CROSS_DOCUMENT_TEST_REPORT.md",
        ):
            opt_path = PROJECT_ROOT / opt_name
            if opt_path.exists():
                add_file(opt_path)

        # Application source, frontend, scripts, tests, models
        for folder in ("app", "frontend", "scripts", "tests", "models"):
            for p in sorted((PROJECT_ROOT / folder).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts and p.suffix != ".pyc":
                    add_file(p)

        # Core data files, benchmark JSONs, and dataset manifests (omit bulk raw crop directories)
        for p in sorted((PROJECT_ROOT / "data").iterdir()):
            if p.is_file():
                add_file(p)
        v2_dir = PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2"
        if v2_dir.exists():
            for p in sorted(v2_dir.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    add_file(p)
        for vis_dir_name in ("doclaynet_regions", "visual_layout_v2"):
            m_path = PROJECT_ROOT / "data" / vis_dir_name / "manifest.json"
            if m_path.exists():
                add_file(m_path)

        # Authoritative documentation (markdown, JSON results, TeX/BibTeX, scanned sample, and revised figures)
        docs_dir = PROJECT_ROOT / "docs"
        for p in sorted(docs_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".md", ".json", ".tex", ".bib", ".png"}:
                add_file(p)
        for fname in figs:
            f_path = docs_dir / "diagrams" / fname
            if f_path.exists():
                add_file(f_path)

        # Submission folder contents (README + freshly built Overleaf zip)
        add_file(SUBMISSION_DIR / "README.md")
        add_file(SUBMISSION_DIR / "IEEE_PAPER_OVERLEAF.zip")

    with zipfile.ZipFile(out_zip, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt entry in Submission ZIP: {bad}"
    return out_zip


def main() -> None:
    overleaf = build_overleaf_zip()
    sub = build_submission_zip()
    for p in (overleaf, sub):
        print(f"BUILT {p.relative_to(PROJECT_ROOT).as_posix()}: size={p.stat().st_size} bytes, sha256={_sha256(p)}")


if __name__ == "__main__":
    main()
