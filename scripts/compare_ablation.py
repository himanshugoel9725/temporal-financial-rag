# scripts/compare_ablation.py

"""
Compare Temporal Filtering ON vs OFF (Ablation Study)

Loads:
    - output/eval_results.json              (semantic + temporal ON)
    - output/eval_no_temporal_results.json   (semantic + temporal OFF)

Produces:
    - output/ablation_comparison.tsv         (side-by-side table with TRCR)
    - Terminal summary with TABLE 1 (Coverage) and TABLE 2 (TRCR Contamination)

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
    n = len(on_results)

    # ========================================================================
    # TSV Export (with TRCR columns)
    # ========================================================================

    tsv_path = "output/ablation_comparison.tsv"
    with open(tsv_path, "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow([
            "Question",
            "Temporal Anchor",
            "Coverage (ON)", "Coverage (OFF)", "Δ Coverage",
            "TRCR-K Before (ON)", "TRCR-N After (ON)",
            "TRCR-K (OFF)", "TRCR-N (OFF)",
            "Found (ON)", "Found (OFF)",
            "Missing (ON)", "Missing (OFF)",
        ])

        for on, off in zip(on_results, off_results):
            delta = on["coverage"] - off["coverage"]
            sign = "+" if delta > 0 else ""

            writer.writerow([
                on["question"],
                on.get("temporal_anchor", ""),
                f"{on['coverage']:.0%}",
                f"{off['coverage']:.0%}",
                f"{sign}{delta:.0%}",
                f"{on.get('trcr_topk_before_filter', 0):.0%}",
                f"{on.get('trcr_topn_after_filter', 0):.0%}",
                f"{off.get('trcr_topk', 0):.0%}",
                f"{off.get('trcr_topn', 0):.0%}",
                "; ".join(on["found_keywords"]),
                "; ".join(off["found_keywords"]),
                "; ".join(on["missing_keywords"]),
                "; ".join(off["missing_keywords"]),
            ])

    print(f"💾 Ablation comparison saved to {tsv_path}\n")

    # ========================================================================
    # TABLE 1: Coverage Comparison
    # ========================================================================

    print("=" * 100)
    print("TABLE 1: KEYWORD COVERAGE COMPARISON")
    print("=" * 100)
    print(f"{'Question':<55} {'ON':>8} {'OFF':>8} {'Δ':>8}")
    print("-" * 100)

    on_total_cov = 0
    off_total_cov = 0

    for on, off in zip(on_results, off_results):
        q = on["question"][:52] + "..." if len(on["question"]) > 52 else on["question"]
        delta = on["coverage"] - off["coverage"]
        sign = "+" if delta > 0 else ""
        arrow = "⬆" if delta > 0 else ("⬇" if delta < 0 else "➡")

        on_total_cov += on["coverage"]
        off_total_cov += off["coverage"]

        print(f"  {q:<53} {on['coverage']:>6.0%}   {off['coverage']:>6.0%}   {arrow} {sign}{delta:.0%}")

    avg_on = on_total_cov / n if n else 0
    avg_off = off_total_cov / n if n else 0
    avg_delta = avg_on - avg_off
    print("-" * 100)
    print(f"  {'AVERAGE':<53} {avg_on:>6.0%}   {avg_off:>6.0%}   "
          f"{'⬆' if avg_delta > 0 else '⬇' if avg_delta < 0 else '➡'} "
          f"{'+' if avg_delta > 0 else ''}{avg_delta:.0%}")
    print("=" * 100)

    # ========================================================================
    # TABLE 2: TRCR Comparison
    # ========================================================================

    print("\n" + "=" * 120)
    print("TABLE 2: TEMPORAL RETRIEVAL CONTAMINATION RATE (TRCR)")
    print("=" * 120)
    print(f"{'Question':<40} {'|':>2} {'ON: K-before':>12} {'ON: N-after':>12} {'|':>2} {'OFF: K':>8} {'OFF: N':>8} {'|':>2} {'Filter effect':>14}")
    print("-" * 120)

    total_on_k_before = 0
    total_on_n_after = 0
    total_off_k = 0
    total_off_n = 0

    for on, off in zip(on_results, off_results):
        q = on["question"][:37] + "..." if len(on["question"]) > 37 else on["question"]

        on_k = on.get("trcr_topk_before_filter", 0)
        on_n = on.get("trcr_topn_after_filter", 0)
        off_k = off.get("trcr_topk", 0)
        off_n = off.get("trcr_topn", 0)

        total_on_k_before += on_k
        total_on_n_after += on_n
        total_off_k += off_k
        total_off_n += off_n

        # Filter effect: show if filter removed contamination
        if on_k > 0 and on_n == 0:
            effect = "✅ blocked"
        elif on_k > 0 and on_n > 0:
            effect = "⚠️ partial"
        elif off_k > 0:
            effect = "🔍 present"
        else:
            effect = "— clean"

        print(f"  {q:<38} | {on_k:>10.0%}   {on_n:>10.0%}   | {off_k:>6.0%}   {off_n:>6.0%}   | {effect:>13}")

    avg_on_k = total_on_k_before / n if n else 0
    avg_on_n = total_on_n_after / n if n else 0
    avg_off_k = total_off_k / n if n else 0
    avg_off_n = total_off_n / n if n else 0

    print("-" * 120)
    print(f"  {'AVERAGE':<38} | {avg_on_k:>10.1%}   {avg_on_n:>10.1%}   | {avg_off_k:>6.1%}   {avg_off_n:>6.1%}   |")
    print("=" * 120)

    # ========================================================================
    # Contamination Detail (OFF pipeline — what leaked to GPT)
    # ========================================================================

    print("\n📋 CONTAMINATION DETAILS (superseded chunks in OFF pipeline)")
    print("-" * 100)

    any_contam = False
    for off in off_results:
        # Support both old and new field names
        contam_list = off.get("contaminated_chunks_topn", off.get("contaminated_chunks", []))
        if contam_list:
            any_contam = True
            print(f"\n  Q: {off['question']}")
            print(f"  📅 Target date: {off.get('temporal_anchor', 'None')}")
            for c in contam_list:
                print(f"    ⚠️  {c['source_pdf']} | chunk: {c.get('chunk_id', 'N/A')} | "
                      f"effective: {c.get('effective_date', 'N/A')} | superseded: {c['superseded_on']}")

    if not any_contam:
        print("  ✅ No contamination detected in any query (OFF pipeline).")
        print("     (Corpus may not contain enough superseded overlap to expose failure.)")

    # ========================================================================
    # Interpretation
    # ========================================================================

    print("\n" + "=" * 100)
    print("INTERPRETATION GUIDE:")
    print("  - TRCR-K (before filter): contamination present in FAISS retrieval")
    print("  - TRCR-N (after filter ON): should be 0% — filter removes all superseded chunks")
    print("  - TRCR-N (OFF): contamination that LEAKED into GPT context without filtering")
    print("  - Coverage Δ > 0: temporal filtering improved answer quality")
    print("  - TRCR-K > 0 AND TRCR-N(ON) = 0%: filter working correctly")
    print("  - If both metrics show improvement → strong evidence for temporal constraints")
    print("=" * 100)


if __name__ == "__main__":
    main()
