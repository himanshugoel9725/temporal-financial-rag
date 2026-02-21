# scripts/compare_ablation.py

"""
Compare Temporal Filtering ON vs OFF (Ablation Study)

Loads:
    - output/eval_results.json              (semantic + temporal ON)
    - output/eval_no_temporal_results.json   (semantic + temporal OFF)

Produces:
    - output/ablation_comparison.tsv         (side-by-side table)
    - Terminal summary with contamination analysis

USAGE:
    cd /Users/himanshugoel/Documents/graph
    conda run -n graph-env --no-capture-output python scripts/compare_ablation.py
"""

import json
import csv
from pathlib import Path


def load_results(filepath):
    with open(filepath, "r") as f:
        return json.load(f)


def main():
    temporal_on_path = Path("output/eval_results.json")
    temporal_off_path = Path("output/eval_no_temporal_results.json")

    if not temporal_on_path.exists():
        print("❌ output/eval_results.json not found. Run scripts/run_eval.py first.")
        return
    if not temporal_off_path.exists():
        print("❌ output/eval_no_temporal_results.json not found. Run scripts/run_eval_no_temporal.py first.")
        return

    on_results = load_results(temporal_on_path)
    off_results = load_results(temporal_off_path)

    # ========================================================================
    # TSV Export
    # ========================================================================

    tsv_path = "output/ablation_comparison.tsv"
    with open(tsv_path, "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow([
            "Question",
            "Temporal Anchor",
            "Coverage (ON)", "Coverage (OFF)",
            "Δ Coverage",
            "Contaminated Chunks (OFF)",
            "Found (ON)", "Found (OFF)",
            "Missing (ON)", "Missing (OFF)",
        ])

        for on, off in zip(on_results, off_results):
            delta = on["coverage"] - off["coverage"]
            sign = "+" if delta > 0 else ""
            contam = off.get("contamination_count", "N/A")

            writer.writerow([
                on["question"],
                on.get("temporal_anchor", ""),
                f"{on['coverage']:.0%}",
                f"{off['coverage']:.0%}",
                f"{sign}{delta:.0%}",
                contam,
                "; ".join(on["found_keywords"]),
                "; ".join(off["found_keywords"]),
                "; ".join(on["missing_keywords"]),
                "; ".join(off["missing_keywords"]),
            ])

    print(f"💾 Ablation comparison saved to {tsv_path}\n")

    # ========================================================================
    # Terminal Summary
    # ========================================================================

    print("=" * 100)
    print(f"{'Question':<55} {'ON':>8} {'OFF':>8} {'Δ':>8} {'Contam':>8}")
    print("=" * 100)

    on_total = 0
    off_total = 0
    total_contam = 0

    for on, off in zip(on_results, off_results):
        q = on["question"][:52] + "..." if len(on["question"]) > 52 else on["question"]
        delta = on["coverage"] - off["coverage"]
        sign = "+" if delta > 0 else ""
        contam = off.get("contamination_count", 0)

        on_total += on["coverage"]
        off_total += off["coverage"]
        total_contam += contam

        arrow = "⬆" if delta > 0 else ("⬇" if delta < 0 else "➡")

        print(f"  {q:<53} {on['coverage']:>6.0%}   {off['coverage']:>6.0%}   {arrow} {sign}{delta:.0%}   {contam:>5}")

    n = len(on_results)
    print("=" * 100)
    print(f"  {'AVERAGE':<53} {on_total/n:>6.0%}   {off_total/n:>6.0%}   "
          f"{'⬆' if on_total > off_total else '⬇'} "
          f"{'+' if on_total > off_total else ''}{(on_total-off_total)/n:.0%}   "
          f"{total_contam:>5}")
    print("=" * 100)

    # ========================================================================
    # Contamination Detail
    # ========================================================================

    print("\n📋 CONTAMINATION DETAILS (chunks sent to GPT-4 that were already superseded)")
    print("-" * 100)

    any_contam = False
    for off in off_results:
        contam_list = off.get("contaminated_chunks", [])
        if contam_list:
            any_contam = True
            print(f"\n  Q: {off['question']}")
            print(f"  📅 Target date: {off.get('temporal_anchor', 'None')}")
            for c in contam_list:
                print(f"    ⚠️  {c['source_pdf']} | effective: {c['effective_date']} | superseded: {c['superseded_on']}")

    if not any_contam:
        print("  ✅ No contamination detected in any query.")
        print("     (Corpus may not contain enough superseded overlap to expose failure.)")

    print("\n" + "=" * 100)
    print("INTERPRETATION GUIDE:")
    print("  - If coverage drops with filtering OFF → temporal filtering improves answer quality")
    print("  - If contamination > 0 with filtering OFF → superseded docs leaked into context")
    print("  - If both → strong evidence for temporal constraints in regulatory RAG")
    print("  - If neither → chunking strategy is the dominant factor, not temporal filtering")
    print("=" * 100)


if __name__ == "__main__":
    main()
