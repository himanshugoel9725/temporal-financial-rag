# scripts/run_eval.py

"""
Automated Evaluation Harness for RAG Pipeline (Temporal Filtering ON)

PURPOSE:
    Runs a set of test queries through the full pipeline:
        Query → Embed → FAISS search → Temporal filter → GPT-4 answer → Keyword check

    Also computes TRCR (Temporal Retrieval Contamination Rate) — the fraction of
    retrieved chunks that are superseded at the query's temporal anchor date.
    TRCR is measured BEFORE temporal filtering (what would have leaked) and
    AFTER filtering (should be 0% if filter works correctly).

METRICS:
    - Keyword coverage: fraction of expected keywords present in GPT answer
    - TRCR (top-K, before filter): contamination rate across full FAISS retrieval
    - TRCR (top-N, after filter): contamination rate in chunks sent to GPT-4

OUTPUT:
    - Per-question: matched/missing keywords + coverage score + TRCR
    - Overall: total coverage + avg TRCR
    - Saves full results to output/eval_results.json for research paper

USAGE:
    cd /Users/himanshugoel/Documents/graph
    conda run -n graph-env --no-capture-output python scripts/run_eval.py
"""

import sys
import os

# Add src/ to path so we can import utils
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from dotenv import load_dotenv
load_dotenv()

import json
import re
import numpy as np
from datetime import datetime
from dateutil import parser as dateparser
from openai import OpenAI
import faiss
from utils import load_faiss_index, load_metadata, get_query_embedding


# ============================================================================
# CONFIGURATION
# ============================================================================

TEST_FILE = "test_queries_eval.json"
INDEX_FILE = "output/supersession_index.faiss"
META_FILE = "output/supersession_metadata.jsonl"
RESULTS_FILE = "output/eval_results.json"

TOP_K = 10          # How many chunks to retrieve from FAISS
TOP_N_FOR_GPT = 5   # How many valid chunks to send to GPT-4

client = OpenAI()


# ============================================================================
# LOAD INDEX & METADATA (same as query_gpt_answer.py)
# ============================================================================

print("🔧 Loading FAISS index and metadata...")
index = load_faiss_index(INDEX_FILE)
metadata = load_metadata(META_FILE)
print(f"   Index: {index.ntotal} vectors | Metadata: {len(metadata)} entries\n")


# ============================================================================
# FUNCTIONS (reused from query_gpt_answer.py logic)
# ============================================================================

def filter_by_time(chunks, target_date):
    """Keep chunks valid at target_date (not yet superseded)."""
    return [
        chunk for chunk in chunks
        if chunk["superseded_on"] is None
        or dateparser.parse(chunk["superseded_on"]) > target_date
    ]


def extract_date_from_query(query):
    """Try to parse a temporal anchor from the query text."""
    # Look for "Month YYYY" pattern first
    match = re.search(
        r'\b(January|February|March|April|May|June|July|August|'
        r'September|October|November|December)\s+\d{4}\b',
        query, re.IGNORECASE
    )
    date_str = match.group(0) if match else query

    try:
        parsed = dateparser.parse(date_str, fuzzy=True)
        if parsed and 1900 < parsed.year < 2100:
            return parsed
    except Exception:
        pass
    return None


def detect_contamination(chunks, target_date):
    """
    Identify superseded chunks in a retrieval set.
    A chunk is 'contaminated' if superseded_on is not None AND superseded_on < target_date.
    Returns (count, detail_list).
    """
    if target_date is None:
        return 0, []

    contaminated = []
    for c in chunks:
        sup = c.get("superseded_on")
        if sup is not None:
            try:
                sup_dt = dateparser.parse(str(sup))
                if sup_dt and sup_dt < target_date:
                    contaminated.append({
                        "chunk_id": c.get("chunk_id"),
                        "source_pdf": c.get("source_pdf"),
                        "superseded_on": str(sup),
                        "effective_date": c.get("effective_date"),
                    })
            except Exception:
                pass
    return len(contaminated), contaminated


GPT_PROMPT = """
You are a helpful assistant. Use the context provided below to answer the user query. 
Cite specific sources as [1], [2], etc. from the provided chunks. Be precise, comprehensive, and avoid guessing.

User Query:
"{query}"

Context Chunks:
{context}

Answer:
"""


def answer_with_gpt(query, relevant_chunks):
    """Send query + retrieved chunks to GPT-4, return answer + sources."""
    context = ""
    sources = {}
    for i, chunk in enumerate(relevant_chunks):
        tag = f"[{i+1}]"
        context += f"{tag} {chunk['text']}\n"
        sources[tag] = {
            "chunk_id": chunk.get("chunk_id"),
            "source_pdf": chunk.get("source_pdf"),
            "effective_date": chunk.get("effective_date"),
            "superseded_on": chunk.get("superseded_on"),
        }

    prompt = GPT_PROMPT.format(query=query, context=context.strip())

    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": "You are a regulatory policy assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )
    return response.choices[0].message.content, sources


def run_single_query(query):
    """
    Full RAG pipeline for one query:
        embed → FAISS search → measure TRCR before filter → temporal filter
        → measure TRCR after filter → GPT-4 → answer
    Returns: (answer, sources, target_date, retrieved_metadata_topk,
              contam_before_topk, contam_before_topk_details,
              contam_after_topn, contam_after_topn_details,
              trcr_topk_before, trcr_topn_after)
    """
    # 1. Embed query
    query_emb = get_query_embedding(query)

    # 2. Search FAISS
    D, I = index.search(np.array([query_emb]), k=TOP_K)
    retrieved = [metadata[i] for i in I[0]]

    # 3. Temporal anchor
    target_date = extract_date_from_query(query)

    # 4. TRCR BEFORE filtering (top-K retrieval — what would leak without filter)
    contam_before_topk, contam_before_topk_details = detect_contamination(retrieved, target_date)
    trcr_topk_before = contam_before_topk / len(retrieved) if retrieved else 0

    # Store retrieved metadata for audit
    retrieved_metadata_topk = [
        {
            "chunk_id": c.get("chunk_id"),
            "source_pdf": c.get("source_pdf"),
            "effective_date": c.get("effective_date"),
            "superseded_on": c.get("superseded_on"),
        }
        for c in retrieved
    ]

    # 5. Apply temporal filter
    if target_date:
        valid = filter_by_time(retrieved, target_date)
    else:
        valid = retrieved

    if not valid:
        return ("(No valid chunks found after temporal filtering)", {}, target_date,
                retrieved_metadata_topk,
                contam_before_topk, contam_before_topk_details,
                0, [], trcr_topk_before, 0.0)

    # 6. TRCR AFTER filtering (top-N sent to GPT — should be 0 if filter works)
    gpt_chunks = valid[:TOP_N_FOR_GPT]
    contam_after_topn, contam_after_topn_details = detect_contamination(gpt_chunks, target_date)
    trcr_topn_after = contam_after_topn / len(gpt_chunks) if gpt_chunks else 0

    # 7. GPT-4 answer
    answer, sources = answer_with_gpt(query, gpt_chunks)
    return (answer, sources, target_date, retrieved_metadata_topk,
            contam_before_topk, contam_before_topk_details,
            contam_after_topn, contam_after_topn_details,
            trcr_topk_before, trcr_topn_after)


def check_keywords(answer, expected_keywords):
    """Check which expected keywords appear in the answer (case-insensitive)."""
    answer_lower = answer.lower()
    found = []
    missing = []
    for kw in expected_keywords:
        if kw.lower() in answer_lower:
            found.append(kw)
        else:
            missing.append(kw)
    return found, missing


# ============================================================================
# MAIN: RUN ALL TEST CASES
# ============================================================================

def main():
    # Load test cases
    with open(TEST_FILE, "r") as f:
        test_cases = json.load(f)

    print(f"📋 Loaded {len(test_cases)} test cases from {TEST_FILE}\n")
    print("=" * 80)

    results = []
    total_found = 0
    total_expected = 0
    total_contam_before_topk = 0
    total_contam_after_topn = 0

    for idx, case in enumerate(test_cases):
        question = case["question"]
        expected = case["expected_keywords"]

        print(f"\n🔍 Test {idx+1}/{len(test_cases)}: {question}")

        # Run full pipeline
        (answer, sources, target_date, retrieved_meta,
         contam_before_topk, contam_before_topk_details,
         contam_after_topn, contam_after_topn_details,
         trcr_topk_before, trcr_topn_after) = run_single_query(question)

        # Check keywords
        found, missing = check_keywords(answer, expected)
        coverage = len(found) / len(expected) if expected else 0

        total_found += len(found)
        total_expected += len(expected)
        total_contam_before_topk += contam_before_topk
        total_contam_after_topn += contam_after_topn

        # Display results
        if target_date:
            print(f"   📅 Temporal anchor: {target_date.strftime('%B %Y')}")
        print(f"   ✅ Found:   {found}")
        print(f"   ❌ Missing: {missing}")
        print(f"   📊 Coverage: {len(found)}/{len(expected)} ({coverage:.0%})")
        print(f"   🔬 TRCR top-K (before filter): {trcr_topk_before:.0%} ({contam_before_topk}/{TOP_K} superseded)")
        print(f"   🔬 TRCR top-N (after filter):  {trcr_topn_after:.0%} ({contam_after_topn}/{TOP_N_FOR_GPT} superseded)")
        if contam_before_topk > 0:
            print(f"   ⚠️  Superseded chunks caught by filter:")
            for c in contam_before_topk_details:
                print(f"      → {c['chunk_id']} | {c['source_pdf']} | superseded: {c['superseded_on']}")
        print(f"\n   💬 Answer preview: {answer[:200]}...")
        print("-" * 80)

        # Store for JSON export (with TRCR at both levels)
        results.append({
            "question": question,
            "expected_keywords": expected,
            "found_keywords": found,
            "missing_keywords": missing,
            "coverage": coverage,
            "temporal_anchor": target_date.isoformat() if target_date else None,
            "answer": answer,
            "sources": sources,
            "retrieved_metadata": retrieved_meta,
            "contamination_topk_before_filter": contam_before_topk,
            "contaminated_chunks_topk_before_filter": contam_before_topk_details,
            "contamination_topn_after_filter": contam_after_topn,
            "contaminated_chunks_topn_after_filter": contam_after_topn_details,
            "trcr_topk_before_filter": trcr_topk_before,
            "trcr_topn_after_filter": trcr_topn_after,
            "pipeline": "semantic_temporal_filtering_on",
        })

    # ========================================================================
    # SUMMARY
    # ========================================================================

    overall = total_found / total_expected if total_expected else 0
    n_queries = len(test_cases)
    avg_trcr_topk_before = sum(r["trcr_topk_before_filter"] for r in results) / n_queries if n_queries else 0
    avg_trcr_topn_after = sum(r["trcr_topn_after_filter"] for r in results) / n_queries if n_queries else 0

    print("\n" + "=" * 80)
    print("📊 OVERALL EVALUATION SUMMARY (Temporal Filtering ON)")
    print("=" * 80)
    print(f"   Total test cases:            {n_queries}")
    print(f"   Keywords matched:            {total_found}/{total_expected} ({overall:.0%})")
    print(f"   Contaminated before filter:  {total_contam_before_topk} chunks (caught by filter)")
    print(f"   Contaminated after filter:   {total_contam_after_topn} chunks (leaked to GPT)")
    print(f"   Avg TRCR (top-K, before):    {avg_trcr_topk_before:.1%}")
    print(f"   Avg TRCR (top-N, after):     {avg_trcr_topn_after:.1%}")
    print(f"   Per-question scores:")
    for i, r in enumerate(results):
        emoji = "✅" if r["coverage"] >= 0.6 else "⚠️" if r["coverage"] >= 0.3 else "❌"
        trcr_str = f" | TRCR-K={r['trcr_topk_before_filter']:.0%}→N={r['trcr_topn_after_filter']:.0%}"
        print(f"     {emoji} Q{i+1}: {r['coverage']:.0%}{trcr_str} — {r['question'][:50]}...")
    print("=" * 80)

    # Save full results
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n💾 Full results saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
