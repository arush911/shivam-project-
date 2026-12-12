"""Phase 6.4 Archive Packaging & Project Manifest Generator."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUBMISSION_DIR = PROJECT_ROOT / "submission"
SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(args: List[str]) -> str:
    return subprocess.check_output(["git", *args], cwd=str(PROJECT_ROOT), text=True, encoding="utf-8").strip()


def build_overleaf_zip() -> Path:
    out_zip = SUBMISSION_DIR / "IEEE_PAPER_OVERLEAF.zip"
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(PROJECT_ROOT / "docs" / "FINAL_IEEE_PAPER.tex", "FINAL_IEEE_PAPER.tex")
        zf.write(PROJECT_ROOT / "docs" / "FINAL_IEEE_REFERENCES.bib", "FINAL_IEEE_REFERENCES.bib")
        zf.write(PROJECT_ROOT / "docs" / "diagrams" / "fig1_final_architecture.png", "figures/fig1_final_architecture.png")
        zf.write(PROJECT_ROOT / "docs" / "diagrams" / "fig2_evaluation_summary.png", "figures/fig2_evaluation_summary.png")
    with zipfile.ZipFile(out_zip, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt entry in Overleaf ZIP: {bad}"
    return out_zip


def build_submission_zip() -> Path:
    out_zip = SUBMISSION_DIR / "FINAL_PROJECT_SUBMISSION.zip"
    docs_keep = {
        "FINAL_PROJECT_REPORT.md",
        "FINAL_EVALUATION_SUMMARY.md",
        "FINAL_TEST_REPORT.md",
        "FINAL_SUBMISSION_CHECKLIST.md",
        "FINAL_DEMONSTRATION_GUIDE.md",
        "FINAL_IEEE_PAPER.tex",
        "FINAL_IEEE_REFERENCES.bib",
        "FINAL_PAPER_CONTENT.md",
        "FINAL_PAPER_VALIDATION.md",
        "PHASE6_3_FINAL_ARCHITECTURE.md",
        "PHASE6_3_INTEGRATION_AUDIT.md",
        "PHASE6_3_INTEGRATION_DESIGN.md",
        "PHASE6_3_INTEGRATION_REPORT.md",
        "PHASE6_3_REGRESSION_REPORT.md",
        "PHASE6_3_LIMITATIONS.md",
        "PHASE6_3_RESULTS.json",
        "PHASE6_4_SMOKE_RESULTS.json",
        "PHASE6_2_RESULTS.json",
        "PHASE6_1_CORRECTED_RESULTS.json",
        "INDEPENDENT_EXTERNAL_VALIDATION_PROTOCOL.md",
        "DATASET_AND_CUDA_GUIDE.md",
        "EXPERIMENT_B_RESNET18.json",
        "EVALUATION_RESULTS.json",
        "PHASE3_OCR_INGESTION_RESULTS.json",
        "PHASE4_EXTRACTION_KG_RESULTS.json",
        "PHASE5_1_CORRECTIVE_RESULTS.json",
        "sample_university_scanned.png",
    }

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        root_prefix = "Symbolic_Document_QA_Project"

        def add_file(src: Path, rel_override: str | None = None) -> None:
            rel = rel_override if rel_override is not None else src.relative_to(PROJECT_ROOT).as_posix()
            zf.write(src, f"{root_prefix}/{rel}")

        # Root metadata & updated submission README
        add_file(PROJECT_ROOT / "requirements.txt")
        add_file(SUBMISSION_DIR / "README.md", "README.md")

        # Application source, frontend, scripts, tests, models
        for folder in ("app", "frontend", "scripts", "tests", "models"):
            for p in sorted((PROJECT_ROOT / folder).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                    add_file(p)

        # Data (include sample files, full 600-QA DEV/Frozen corpus, and visual manifests; omit bulk crop caches)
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

        # Selected canonical docs & final figures
        for fname in sorted(docs_keep):
            fp = PROJECT_ROOT / "docs" / fname
            if fp.exists():
                add_file(fp)
        for diag_name in ("fig1_final_architecture.png", "fig2_evaluation_summary.png"):
            dp = PROJECT_ROOT / "docs" / "diagrams" / diag_name
            if dp.exists():
                add_file(dp)

    with zipfile.ZipFile(out_zip, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt entry in Submission ZIP: {bad}"
    return out_zip


def main() -> None:
    overleaf_zip = build_overleaf_zip()
    sub_zip = build_submission_zip()

    with zipfile.ZipFile(overleaf_zip, "r") as zf:
        overleaf_entries = [{"name": i.filename, "bytes": i.file_size} for i in zf.infolist()]
    with zipfile.ZipFile(sub_zip, "r") as zf:
        sub_count = len(zf.infolist())

    app_hashes = {
        f"app/{p.name}": _sha256(p)
        for p in sorted((PROJECT_ROOT / "app").glob("*.py"))
    }
    key_files = [
        "models/resnet18_doclaynet.pt",
        "models/resnet18_config.json",
        "frontend/index.html",
        "frontend/app.js",
        "frontend/styles.css",
        "requirements.txt",
        "docs/FINAL_IEEE_PAPER.tex",
        "docs/FINAL_IEEE_REFERENCES.bib",
        "docs/FINAL_PROJECT_REPORT.md",
        "docs/FINAL_EVALUATION_SUMMARY.md",
        "docs/FINAL_TEST_REPORT.md",
        "docs/FINAL_DEMONSTRATION_GUIDE.md",
        "docs/FINAL_SUBMISSION_CHECKLIST.md",
        "docs/PHASE6_3_RESULTS.json",
        "docs/PHASE6_4_SMOKE_RESULTS.json",
        "submission/README.md",
        "submission/IEEE_PAPER_OVERLEAF.zip",
        "submission/FINAL_PROJECT_SUBMISSION.zip",
    ]
    key_hashes = {
        rel: {"bytes": (PROJECT_ROOT / rel).stat().st_size, "sha256": _sha256(PROJECT_ROOT / rel)}
        for rel in key_files
        if (PROJECT_ROOT / rel).exists()
    }

    manifest: Dict[str, Any] = {
        "generated_timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "project": "AI-Based Document Question Answering System Using Hybrid Symbolic Reasoning and Visual Document Understanding",
        "author": {"name": "Shivam Gupta", "roll_number": "25ETAI410138", "affiliation": "Faculty of Engineering & Technology, B.Tech., Ramaiah University of Applied Sciences, Bengaluru, India"},
        "base_accepted_checkpoint": {
            "phase63_commit": _git(["rev-parse", "phase-6.3-accepted^{}"]),
            "phase63_tag_object": _git(["rev-parse", "phase-6.3-accepted"]),
        },
        "target_final_tag": "phase-6.4-final",
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cuda_status": "UNTESTED (CPU-only execution)",
            "latex_compiler_local": "NOT INSTALLED (Overleaf bundle packaged for cloud compilation)",
        },
        "dataset_references": {
            "doclaynet_regions": "data/doclaynet_regions/manifest.json (1,215 crops; 5 classes; CDLA-Permissive-1.0)",
            "visual_layout_v2": "data/visual_layout_v2/manifest.json (6,351 DocLayNet 9-class + 500 PubLayNet crops)",
            "expanded_qa_benchmark_v2": "data/expanded_qa_benchmark_v2/benchmark_manifest.json (360 DEV / 240 Frozen)",
        },
        "evaluation_artifacts": [
            "docs/EVALUATION_RESULTS.json",
            "docs/EXPERIMENT_B_RESNET18.json",
            "docs/PHASE3_OCR_INGESTION_RESULTS.json",
            "docs/PHASE4_EXTRACTION_KG_RESULTS.json",
            "docs/PHASE5_1_CORRECTIVE_RESULTS.json",
            "docs/PHASE6_1_CORRECTED_RESULTS.json",
            "docs/PHASE6_2_RESULTS.json",
            "docs/PHASE6_3_RESULTS.json",
            "docs/PHASE6_4_SMOKE_RESULTS.json",
        ],
        "app_sha256": app_hashes,
        "artifact_hashes": key_hashes,
        "archives_verified": {
            "overleaf_zip": {"path": "submission/IEEE_PAPER_OVERLEAF.zip", "bytes": overleaf_zip.stat().st_size, "entries": overleaf_entries, "crc_ok": True},
            "submission_zip": {"path": "submission/FINAL_PROJECT_SUBMISSION.zip", "bytes": sub_zip.stat().st_size, "entry_count": sub_count, "crc_ok": True},
        },
    }
    out_manifest = PROJECT_ROOT / "docs" / "FINAL_PROJECT_MANIFEST.json"
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("Overleaf ZIP:", overleaf_zip, overleaf_zip.stat().st_size, "bytes, entries:", [e["name"] for e in overleaf_entries])
    print("Submission ZIP:", sub_zip, sub_zip.stat().st_size, "bytes, entries count:", sub_count)


if __name__ == "__main__":
    main()
