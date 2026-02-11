# scripts/compare_results.py

"""
Compare baseline vs semantic chunking eval results.
Produces:
    1. eval_results.tsv          — semantic chunking results (for appendix)
    2. baseline_results.tsv      — old fixed-size chunking results (for appendix)
    3. comparison_summary.tsv    — side-by-side comparison table (for paper body)

USAGE:
    conda run -n graph-env --no-capture-output python scripts/compare_results.py
"""

import json
import csv
from pathlib import Path


def load_results(filepath):
    with open(filepath, "r") as f:
        return json.load(f)


def results_to_tsv(results, output_path, pipeline_label):
    """Export results to TSV for appendix."""
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow([
            "Question", "Pipeline", "Coverage",
            "Found Keywords", "Missing Keywords",
            "Temporal Anchor", "Answer (first 300 chars)"
        ])
        for r in results:
            writer.writerow([
                r["question"],
                pipeline_label,
                f"{r['coverage']:.0%}",
                "; ".join(r["found_keywords"]),
                "; ".join(r["missing_keywords"]),
                r.get("temporal_anchor", ""),
                r["answer"][:300].replace("\n", " ")
            ])
    print(f"  💾 {output_path}")


def build_comparison(semantic_results, baseline_results, output_path):
    """Build side-by-side comparison TSV."""
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow([
            "Question",
            "Baseline Coverage", "Semantic Coverage",
            "Improvement",
            "Baseline Found", "Semantic Found",
            "Baseline Missing", "Semantic Missing",
        ])

        for s, b in zip(semantic_results, baseline_results):
            improvement = s["coverage"] - b["coverage"]
            sign = "+" if improvement > 0 else ""
            writer.writerow([
                s["question"],
                f"{b['coverage']:.0%}",
                f"{s['coverage']:.0%}",
                f"{sign}{improvement:.0%}",
                "; ".join(b["found_keywords"]),
                "; ".join(s["found_keywords"]),
                "; ".join(b["missing_keywords"]),
                "; ".join(s["missing_keywords"]),
            ])
    print(f"  💾 {output_path}")


def main():
    semantic_path = Path("output/eval_results.json")
    baseline_path = Path("output/baseline_results.json")

    if not semantic_path.exists():
        print("❌ output/eval_results.json not found. Run scripts/run_eval.py first.")
        return
    if not baseline_path.exists():
        print("❌ output/baseline_results.json not found. Run scripts/run_baseline_eval.py first.")
        return

    semantic = load_results(semantic_path)
    baseline = load_results(baseline_path)

    print("📊 Exporting results...\n")

    # 1. Individual TSVs
    results_to_tsv(semantic, "output/eval_results.tsv", "semantic_vision")
    results_to_tsv(baseline, "output/baseline_results.tsv", "baseline_fixed_size")

    # 2. Side-by-side comparison
    build_comparison(semantic, baseline, "output/comparison_summary.tsv")

    # 3. Print summary to terminal
    print("\n" + "=" * 90)
    print(f"{'Question':<65} {'Baseline':>10} {'Semantic':>10} {'Δ':>8}")
    print("=" * 90)

    baseline_total = 0
    semantic_total = 0

    for s, b in zip(semantic, baseline):
        q = s["question"][:62] + "..." if len(s["question"]) > 62 else s["question"]
        delta = s["coverage"] - b["coverage"]
        sign = "+" if delta > 0 else ""
        arrow = "⬆" if delta > 0 else ("⬇" if delta < 0 else "➡")

        baseline_total += b["coverage"]
        semantic_total += s["coverage"]

        print(f"  {q:<63} {b['coverage']:>8.0%}   {s['coverage']:>8.0%}   {arrow} {sign}{delta:.0%}")

    n = len(semantic)
    print("=" * 90)
    print(f"  {'AVERAGE':<63} {baseline_total/n:>8.0%}   {semantic_total/n:>8.0%}   ⬆ +{(semantic_total-baseline_total)/n:.0%}")
    print("=" * 90)


if __name__ == "__main__":
    main()
