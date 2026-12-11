"""Command-line interface for the Symbolic Document QA System."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.evaluation import EvaluationRunner
from app.pipeline import SymbolicQAPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Symbolic Document Question Answering CLI")
    parser.add_argument("--file", type=str, help="Path to TXT, DOCX, or PDF document.")
    parser.add_argument("--question", type=str, help="Question to answer from the document.")
    parser.add_argument("--save-kb", type=str, help="Optional path to export the Knowledge Base JSON.")
    parser.add_argument("--evaluate", action="store_true", help="Run the fixed benchmark evaluation dataset.")
    args = parser.parse_args()

    if args.evaluate:
        runner = EvaluationRunner()
        report = runner.run()
        print(json.dumps(report["metrics"], indent=2))
        return

    if not args.file:
        parser.error("--file is required unless --evaluate is specified.")

    pipeline = SymbolicQAPipeline()
    summary = pipeline.process_file(args.file)
    if not summary["success"]:
        print(f"ERROR: {summary['error']}")
        raise SystemExit(1)

    print(
        f"Processed '{args.file}': {summary['extracted_count']} extracted facts, "
        f"{summary['inferred_count']} inferred facts, "
        f"{summary['kb_stats']['entity_count']} entities."
    )

    if args.save_kb:
        pipeline.kb.save_json(Path(args.save_kb))
        print(f"Saved Knowledge Base JSON to {args.save_kb}")

    if args.question:
        ans = pipeline.ask(args.question)
        print("\n--- ANSWER ---")
        print(f"Question : {ans.question}")
        print(f"Answer   : {ans.direct_answer}")
        print(f"Status   : {ans.status}")
        if ans.source_sentences:
            print("Evidence :")
            for s in ans.source_sentences:
                print(f"  - {s}")
        if ans.document_locations:
            print(f"Location : {', '.join(ans.document_locations)}")
        print("Reasoning:")
        for step in ans.reasoning_steps:
            print(f"  {step['step_number']}. [{step['mechanism']}] {step['description']}")


if __name__ == "__main__":
    main()
