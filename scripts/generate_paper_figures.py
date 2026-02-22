#!/usr/bin/env python3
# scripts/generate_paper_figures.py

"""
Generate all figures and tables for the research paper:
    Temporal Contamination in Financial Retrieval-Augmented Generation

Figures:
    fig1_chunk_count.png        — Chunk count comparison (bar)
    fig2_coverage_chunking.png  — Coverage: baseline vs semantic (bar)
    fig3_temporal_ablation.png  — Coverage: temporal ON vs OFF (bar)
    fig4_q8_contamination.png   — Q8 contamination breakdown (grouped bar)
    fig5_architecture.png       — RAG pipeline flow diagram
    fig6_chunk_distribution.png — Chunk length histogram

Tables (printed to terminal + saved as LaTeX):
    table1_corpus.tex           — Corpus summary
    table2_per_query.tex        — Per-query results
    table3_aggregate.tex        — Aggregate metrics

USAGE:
    cd /Users/himanshugoel/Documents/graph
    conda run -n graph-env --no-capture-output python scripts/generate_paper_figures.py
"""

import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import seaborn as sns

# ── Paths ───────────────────────────────────────────────────────
ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
FIG_DIR = ROOT / "artifacts"
FIG_DIR.mkdir(exist_ok=True)

# ── Style ───────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.15)
COLOR_ON = "#2980b9"
COLOR_OFF = "#e74c3c"
COLOR_GREEN = "#27ae60"


# ============================================================================
# LOAD DATA
# ============================================================================

with open(OUT / "eval_results.json") as f:
    eval_on = json.load(f)

with open(OUT / "eval_no_temporal_results.json") as f:
    eval_off = json.load(f)

with open(OUT / "baseline_results.json") as f:
    eval_base = json.load(f)

with open(ROOT / "metadata" / "doc_metadata.json") as f:
    doc_meta = json.load(f)

with open(OUT / "index_metadata.jsonl") as f:
    base_chunks = [json.loads(l) for l in f]

with open(OUT / "supersession_metadata.jsonl") as f:
    sem_chunks = [json.loads(l) for l in f]

print(f"Loaded: {len(eval_on)} ON results, {len(eval_off)} OFF results, "
      f"{len(eval_base)} baseline results")
print(f"Corpus: {len(doc_meta)} documents")
print(f"Chunks: {len(base_chunks)} baseline, {len(sem_chunks)} semantic\n")


# ============================================================================
# FIGURE 1 — Chunk Count Comparison
# ============================================================================

def fig1_chunk_count():
    labels = ["Baseline\n(fixed-size)", "Semantic\n(vision-parsed)"]
    counts = [len(base_chunks), len(sem_chunks)]
    colors = [COLOR_OFF, COLOR_ON]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, counts, color=colors, edgecolor="white", width=0.5)

    for b, v in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, v + 200,
                f"{v:,}", ha="center", va="bottom", fontweight="bold", fontsize=14)

    reduction = (1 - counts[1] / counts[0]) * 100
    ax.annotate(f"−{reduction:.1f}% reduction",
                xy=(1, counts[1]), xytext=(0.5, 6000),
                fontsize=12, color="#555", ha="center",
                arrowprops=dict(arrowstyle="->", color="#555", lw=1.5))

    ax.set_ylabel("Number of Chunks", fontsize=12)
    ax.set_title("Figure 1: Chunk Count Comparison", fontsize=14, fontweight="bold")
    ax.set_ylim(0, max(counts) * 1.15)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    sns.despine()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_chunk_count.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✓ Figure 1 → artifacts/fig1_chunk_count.png")


# ============================================================================
# FIGURE 2 — Coverage Comparison (Chunking)
# ============================================================================

def fig2_coverage_chunking():
    base_cov = np.mean([r["coverage"] for r in eval_base]) * 100
    sem_cov = np.mean([r["coverage"] for r in eval_on]) * 100
    labels = ["Baseline\n(fixed-size)", "Semantic\n(vision-parsed)"]
    values = [base_cov, sem_cov]
    colors = [COLOR_OFF, COLOR_ON]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="white", width=0.5)

    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5,
                f"{v:.0f}%", ha="center", va="bottom", fontweight="bold", fontsize=14)

    improvement = sem_cov - base_cov
    ax.annotate(f"+{improvement:.0f} pp",
                xy=(1, sem_cov), xytext=(0.5, 70),
                fontsize=14, color=COLOR_GREEN, ha="center", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=COLOR_GREEN, lw=2))

    ax.set_ylabel("Keyword Coverage (%)", fontsize=12)
    ax.set_title("Figure 2: Retrieval Quality — Chunking Comparison",
                 fontsize=14, fontweight="bold")
    ax.set_ylim(0, 110)
    ax.axhline(y=50, color="#ddd", ls="--", lw=1, zorder=0)
    sns.despine()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_coverage_chunking.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✓ Figure 2 → artifacts/fig2_coverage_chunking.png")


# ============================================================================
# FIGURE 3 — Temporal Ablation Coverage
# ============================================================================

def fig3_temporal_ablation():
    on_cov = np.mean([r["coverage"] for r in eval_on]) * 100
    off_cov = np.mean([r["coverage"] for r in eval_off]) * 100
    labels = ["Temporal\nFiltering ON", "Temporal\nFiltering OFF"]
    values = [on_cov, off_cov]
    colors = [COLOR_ON, COLOR_OFF]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="white", width=0.5)

    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5,
                f"{v:.0f}%", ha="center", va="bottom", fontweight="bold", fontsize=14)

    delta = on_cov - off_cov
    sign = "+" if delta > 0 else ""
    ax.text(0.5, 0.05, f"Δ = {sign}{delta:.0f} pp",
            transform=ax.transAxes, ha="center", fontsize=13,
            color=COLOR_GREEN if delta > 0 else COLOR_OFF, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc"))

    ax.set_ylabel("Average Keyword Coverage (%)", fontsize=12)
    ax.set_title("Figure 3: Temporal Ablation — Coverage Comparison",
                 fontsize=14, fontweight="bold")
    ax.set_ylim(0, 110)
    sns.despine()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_temporal_ablation.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✓ Figure 3 → artifacts/fig3_temporal_ablation.png")


# ============================================================================
# FIGURE 4 — Q8 Contamination Breakdown (CRITICAL)
# ============================================================================

def fig4_q8_contamination():
    q8_on = eval_on[-1]
    q8_off = eval_off[-1]

    metrics = ["Coverage", "TRCR-N\n(GPT context)"]
    on_vals = [q8_on["coverage"] * 100, q8_on.get("trcr_topn_after_filter", 0) * 100]
    off_vals = [q8_off["coverage"] * 100, q8_off.get("trcr_topn", 0) * 100]

    x = np.arange(len(metrics))
    width = 0.3

    fig, ax = plt.subplots(figsize=(8, 5.5))
    bars_on = ax.bar(x - width/2, on_vals, width, label="Temporal ON",
                     color=COLOR_ON, edgecolor="white")
    bars_off = ax.bar(x + width/2, off_vals, width, label="Temporal OFF",
                      color=COLOR_OFF, edgecolor="white")

    for bars in [bars_on, bars_off]:
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 2,
                    f"{h:.0f}%", ha="center", va="bottom",
                    fontweight="bold", fontsize=13)

    ax.annotate("100% coverage from\nsuperseded law",
                xy=(0 + width/2, off_vals[0]),
                xytext=(0.7, 80), fontsize=10, color=COLOR_OFF, ha="center",
                arrowprops=dict(arrowstyle="->", color=COLOR_OFF, lw=1.5))

    ax.annotate("Zero contamination",
                xy=(1 - width/2, on_vals[1] + 3),
                xytext=(0.3, 40), fontsize=10, color=COLOR_ON, ha="center",
                arrowprops=dict(arrowstyle="->", color=COLOR_ON, lw=1.5))

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=12)
    ax.set_ylabel("Percentage (%)", fontsize=12)
    ax.set_ylim(0, 120)
    ax.set_title("Figure 4: Q8 — VRR/FPI Query Contamination Breakdown",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="upper left", frameon=True)

    ax.text(0.5, -0.12,
            "Q8: \"What are the VRR investment requirements for FPIs "
            "in debt markets as of October 2022?\"",
            transform=ax.transAxes, ha="center", fontsize=9, color="#666",
            style="italic")

    sns.despine()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_q8_contamination.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✓ Figure 4 → artifacts/fig4_q8_contamination.png")


# ============================================================================
# FIGURE 5 — Architecture / Pipeline Flow Diagram
# ============================================================================

def fig5_architecture():
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4)
    ax.axis("off")

    stages = [
        (1.0, "Query", "#8e44ad", "User regulatory\nquestion"),
        (3.2, "Embed", "#2c3e50", "text-embedding\n-3-small"),
        (5.4, "FAISS\nRetrieval", "#2980b9", "Top-K = 10\n(IndexFlatL2)"),
        (7.6, "Temporal\nFilter", "#27ae60", "Remove chunks\nsuperseded_on\n< target_date"),
        (9.8, "GPT-4\nGeneration", "#e67e22", "Top-N = 5\ntemp = 0.2"),
        (12.0, "Answer", "#c0392b", "With source\ncitations"),
    ]

    box_w, box_h = 1.8, 1.6
    y_center = 2.0

    for i, (cx, label, color, detail) in enumerate(stages):
        rect = FancyBboxPatch((cx - box_w/2, y_center - box_h/2), box_w, box_h,
                               boxstyle="round,pad=0.1", facecolor=color, alpha=0.85,
                               edgecolor="white", linewidth=2)
        ax.add_patch(rect)
        ax.text(cx, y_center + 0.1, label, ha="center", va="center",
                fontsize=11, fontweight="bold", color="white")
        ax.text(cx, y_center - box_h/2 - 0.35, detail,
                ha="center", va="top", fontsize=8, color="#555")
        if i < len(stages) - 1:
            next_cx = stages[i + 1][0]
            ax.annotate("", xy=(next_cx - box_w/2 - 0.05, y_center),
                        xytext=(cx + box_w/2 + 0.05, y_center),
                        arrowprops=dict(arrowstyle="-|>", color="#555", lw=2))

    ax.annotate("TRCR-K\nmeasured here",
                xy=(5.4, y_center + box_h/2 + 0.1),
                xytext=(5.4, 3.7), ha="center", fontsize=8, color=COLOR_ON,
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=COLOR_ON, lw=1.2))
    ax.annotate("TRCR-N\nmeasured here",
                xy=(9.8, y_center + box_h/2 + 0.1),
                xytext=(9.8, 3.7), ha="center", fontsize=8, color=COLOR_OFF,
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=COLOR_OFF, lw=1.2))

    ax.set_title("Figure 5: RAG Pipeline Architecture with Temporal Filtering",
                 fontsize=14, fontweight="bold", pad=20)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_architecture.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✓ Figure 5 → artifacts/fig5_architecture.png")


# ============================================================================
# FIGURE 6 — Chunk Distribution Histogram
# ============================================================================

def fig6_chunk_distribution():
    base_words = [len(c.get("text", "").split()) for c in base_chunks]
    sem_words = [len(c.get("text", "").split()) for c in sem_chunks]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(base_words, bins=60, alpha=0.5, color=COLOR_OFF,
            label=f"Baseline (n={len(base_words):,})", density=True,
            edgecolor="white", linewidth=0.4)
    ax.hist(sem_words, bins=30, alpha=0.7, color=COLOR_ON,
            label=f"Semantic (n={len(sem_words):,})", density=True,
            edgecolor="white", linewidth=0.4)
    ax.axvline(np.mean(sem_words), color=COLOR_ON, ls="--", lw=1.5,
               label=f"Semantic mean = {np.mean(sem_words):.0f} words")
    ax.axvline(np.mean(base_words), color=COLOR_OFF, ls="--", lw=1.5,
               label=f"Baseline mean = {np.mean(base_words):.0f} words")

    ax.set_xlabel("Words per Chunk", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Figure 6: Chunk Size Distribution", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, frameon=True)
    ax.set_xlim(0, max(max(sem_words), np.percentile(base_words, 99)) * 1.1)
    sns.despine()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_chunk_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✓ Figure 6 → artifacts/fig6_chunk_distribution.png")


# ============================================================================
# TABLE 1 — Corpus Summary
# ============================================================================

def table1_corpus():
    print("\n" + "=" * 90)
    print("TABLE 1: CORPUS SUMMARY")
    print("=" * 90)
    print(f"  {'Doc ID':<32} {'Type':<32} {'Eff. Date':<12} {'Status':<12}")
    print("-" * 90)
    for doc in doc_meta:
        title = doc["title"][:30]
        eff = doc["effective_date"]
        status = doc["status"]
        if status == "superseded":
            status = f"superseded ({doc.get('superseded_on', '?')})"
        print(f"  {doc['doc_id']:<30} {title:<30} {eff:<12} {status}")
    print("=" * 90)

    latex = r"""\begin{table}[h]
\centering
\caption{Corpus Summary: Indexed Regulatory Documents}
\label{tab:corpus}
\begin{tabular}{llll}
\toprule
\textbf{Doc ID} & \textbf{Type} & \textbf{Eff. Date} & \textbf{Status} \\
\midrule
"""
    for doc in doc_meta:
        doc_id = doc["doc_id"].replace("_", r"\_")
        title = doc["title"]
        eff = doc["effective_date"]
        status = "Superseded (" + doc.get("superseded_on", "?") + ")" if doc["status"] == "superseded" else "Active"
        latex += f"{doc_id} & {title} & {eff} & {status} \\\\\n"
    latex += r"""\bottomrule
\end{tabular}
\end{table}
"""
    tex_path = FIG_DIR / "table1_corpus.tex"
    tex_path.write_text(latex)
    print(f"  → LaTeX: {tex_path}")


# ============================================================================
# TABLE 2 — Per-Query Results
# ============================================================================

def table2_per_query():
    print("\n" + "=" * 120)
    print("TABLE 2: PER-QUERY RESULTS")
    print("=" * 120)
    print(f"  {'Q#':<4} {'Question':<42} {'Cov ON':>7} {'Cov OFF':>8} {'Δ':>6} "
          f"{'TRCR-K':>8} {'TRCR-N ON':>10} {'TRCR-N OFF':>11}")
    print("-" * 120)

    for i, (on, off) in enumerate(zip(eval_on, eval_off)):
        q = on["question"][:39] + "..." if len(on["question"]) > 39 else on["question"]
        cov_on = on["coverage"]
        cov_off = off["coverage"]
        delta = cov_on - cov_off
        trcr_k = on.get("trcr_topk_before_filter", 0)
        trcr_n_on = on.get("trcr_topn_after_filter", 0)
        trcr_n_off = off.get("trcr_topn", 0)
        sign = "+" if delta > 0 else ""
        print(f"  {i+1:<3} {q:<40} {cov_on:>6.0%}   {cov_off:>6.0%}  {sign}{delta:>5.0%}"
              f"   {trcr_k:>6.0%}     {trcr_n_on:>6.0%}      {trcr_n_off:>6.0%}")

    n = len(eval_on)
    avg_on = np.mean([r["coverage"] for r in eval_on])
    avg_off = np.mean([r["coverage"] for r in eval_off])
    avg_d = avg_on - avg_off
    avg_k = np.mean([r.get("trcr_topk_before_filter", 0) for r in eval_on])
    avg_n_on = np.mean([r.get("trcr_topn_after_filter", 0) for r in eval_on])
    avg_n_off = np.mean([r.get("trcr_topn", 0) for r in eval_off])

    print("-" * 120)
    sign = "+" if avg_d > 0 else ""
    print(f"  {'AVG':<3} {'':40} {avg_on:>6.0%}   {avg_off:>6.0%}  {sign}{avg_d:>5.0%}"
          f"   {avg_k:>6.1%}     {avg_n_on:>6.1%}      {avg_n_off:>6.1%}")
    print("=" * 120)

    latex = r"""\begin{table*}[t]
\centering
\caption{Per-Query Evaluation: Coverage and TRCR Across Temporal Filtering Conditions}
\label{tab:per_query}
\begin{tabular}{clcccccc}
\toprule
\textbf{Q\#} & \textbf{Query} & \textbf{Cov (ON)} & \textbf{Cov (OFF)} & \textbf{$\Delta$} & \textbf{TRCR-K} & \textbf{TRCR-N (ON)} & \textbf{TRCR-N (OFF)} \\
\midrule
"""
    for i, (on, off) in enumerate(zip(eval_on, eval_off)):
        q = on["question"][:50].replace("&", r"\&")
        cov_on = on["coverage"]
        cov_off = off["coverage"]
        delta = cov_on - cov_off
        trcr_k = on.get("trcr_topk_before_filter", 0)
        trcr_n_on = on.get("trcr_topn_after_filter", 0)
        trcr_n_off = off.get("trcr_topn", 0)
        sign = "+" if delta > 0 else ""
        latex += (f"{i+1} & {q} & {cov_on:.0%} & {cov_off:.0%} & {sign}{delta:.0%} "
                  f"& {trcr_k:.0%} & {trcr_n_on:.0%} & {trcr_n_off:.0%} \\\\\n")
    latex += r"\midrule" + "\n"
    sign = "+" if avg_d > 0 else ""
    latex += (f"& \\textbf{{Average}} & \\textbf{{{avg_on:.0%}}} & \\textbf{{{avg_off:.0%}}} "
              f"& \\textbf{{{sign}{avg_d:.0%}}} & \\textbf{{{avg_k:.1%}}} "
              f"& \\textbf{{{avg_n_on:.1%}}} & \\textbf{{{avg_n_off:.1%}}} \\\\\n")
    latex += r"""\bottomrule
\end{tabular}
\end{table*}
"""
    tex_path = FIG_DIR / "table2_per_query.tex"
    tex_path.write_text(latex)
    print(f"  → LaTeX: {tex_path}")


# ============================================================================
# TABLE 3 — Aggregate Metrics
# ============================================================================

def table3_aggregate():
    metrics = {
        "Avg Coverage": (
            np.mean([r["coverage"] for r in eval_on]) * 100,
            np.mean([r["coverage"] for r in eval_off]) * 100,
        ),
        "Avg TRCR-K": (
            np.mean([r.get("trcr_topk_before_filter", 0) for r in eval_on]) * 100,
            np.mean([r.get("trcr_topk", 0) for r in eval_off]) * 100,
        ),
        "Avg TRCR-N": (
            np.mean([r.get("trcr_topn_after_filter", 0) for r in eval_on]) * 100,
            np.mean([r.get("trcr_topn", 0) for r in eval_off]) * 100,
        ),
    }

    print("\n" + "=" * 60)
    print("TABLE 3: AGGREGATE METRICS")
    print("=" * 60)
    print(f"  {'Metric':<20} {'Temporal ON':>14} {'Temporal OFF':>14}")
    print("-" * 60)
    for name, (on_v, off_v) in metrics.items():
        print(f"  {name:<20} {on_v:>12.1f}%   {off_v:>12.1f}%")
    print("=" * 60)

    latex = r"""\begin{table}[h]
\centering
\caption{Aggregate Evaluation Metrics}
\label{tab:aggregate}
\begin{tabular}{lcc}
\toprule
\textbf{Metric} & \textbf{Temporal ON} & \textbf{Temporal OFF} \\
\midrule
"""
    for name, (on_v, off_v) in metrics.items():
        on_s = f"{on_v:.1f}\\%" if on_v > 0 else "0\\%"
        off_s = f"{off_v:.1f}\\%" if off_v > 0 else "0\\%"
        latex += f"{name} & {on_s} & {off_s} \\\\\n"
    latex += r"""\bottomrule
\end{tabular}
\end{table}
"""
    tex_path = FIG_DIR / "table3_aggregate.tex"
    tex_path.write_text(latex)
    print(f"  → LaTeX: {tex_path}")


# ============================================================================
# RUN ALL
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("GENERATING PAPER FIGURES AND TABLES")
    print("=" * 60)

    fig1_chunk_count()
    fig2_coverage_chunking()
    fig3_temporal_ablation()
    fig4_q8_contamination()
    fig5_architecture()
    fig6_chunk_distribution()

    table1_corpus()
    table2_per_query()
    table3_aggregate()

    print("\n" + "=" * 60)
    print("ALL DONE — 6 figures + 3 tables saved to artifacts/")
    print("=" * 60)
