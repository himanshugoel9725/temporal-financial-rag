# scripts/run_eval_no_temporal.py

"""
Ablation Evaluation: Semantic Chunking WITHOUT Temporal Filtering

PURPOSE:
    Identical to run_eval.py EXCEPT temporal filtering is disabled.
    This isolates the effect of temporal filtering on retrieval quality.

    Same: index, metadata, embedding model, GPT-4 model, temperature, top-k, prompt, test cases
    Different: filter_by_time is NOT applied — all retrieved chunks go to GPT-4

METRICS:
    - Keyword coverage (same as run_eval.py)
    - Temporal Retrieval Contamination Rate (TRCR):
        TRCR = superseded chunks retrieved / total chunks retrieved
        Measured at two levels:
            TRCR-K: across full top-K retrieval (10 chunks)
            TRCR-N: across top-N sent to GPT-4 (5 chunks)

OUTPUT:
    - Per-question: coverage + TRCR at both levels + retrieved metadata audit
    - Overall: average coverage + average TRCR
    - Saves to output/eval_no_temporal_results.json

USAGE:
    cd /Users/himanshugoel/Documents/graph
    conda run -n graph-env --no-capture-output python scripts/run_eval_no_temporal.py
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
# CONFIGURATION — IDENTICAL to run_eval.py
# ============================================================================

TEST_FILE = "test_queries_eval.json"
INDEX_FILE = "output/supersession_index.faiss"       # Same semantic index
META_FILE = "output/supersession_metadata.jsonl"      # Same metadata
RESULTS_FILE = "output/eval_no_temporal_results.json"  # Different output

TOP_K = 10          # Same top-k
TOP_N_FOR_GPT = 5   # Same top-n

client = OpenAI()


# ============================================================================
# LOAD INDEX & METADATA (identical)
# ============================================================================

print("🔧 Loading FAISS index and metadata...")
print("   ⚠️  MODE: ABLATION — Temporal filtering DISABLED")
index = load_faiss_index(INDEX_FILE)
metadata = load_metadata(META_FILE)
print(f"   Index: {index.ntotal} vectors | Metadata: {len(metadata)} entries\n")


# ============================================================================
# FUNCTIONS
# ============================================================================

def extract_date_from_query(query):
    """Try to parse a temporal anchor from the query text.
    Still needed for contamination analysis even without filtering."""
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
    Count chunks that are temporally contaminated:
    superseded_on is not None AND superseded_on < target_date.
    These are documents already invalid at query time.
    """
    if target_date is None:
        return 0, []

    contaminated = []
    for chunk in chunks:
        superseded_on = chunk.get("superseded_on")
        if superseded_on is not None:
            try:
                sup_date = dateparser.parse(superseded_on)
                if sup_date < target_date:
                    contaminated.append({
                        "chunk_id": chunk.get("chunk_id"),
                        "source_pdf": chunk.get("source_pdf"),
                        "effective_date": chunk.get("effective_date"),
                        "superseded_on": superseded_on,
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
    """Send query + retrieved chunks to GPT-4, return answer + sources.
    Identical to run_eval.py."""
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
    RAG pipeline for one query — NO temporal filtering.
        embed → FAISS search → (skip filter) → GPT-4 → answer
    """
    # 1. Embed query (identical)
    query_emb = get_query_embedding(query)

    # 2. Search FAISS (identical)
    D, I = index.search(np.array([query_emb]), k=TOP_K)
    retrieved = [metadata[i] for i in I[0]]

    # 3. Extract target_date for contamination analysis (NOT for filtering)
    target_date = extract_date_from_query(query)

    # ⚠️ ABLATION: No temporal filtering — use all retrieved chunks
    valid = retrieved

    # 4. Detect contamination at BOTH levels:
    #    - top-K (full retrieval set, 10 chunks)
    #    - top-N (what we send to GPT-4, 5 chunks)
    contam_topk_count, contam_topk_details = detect_contamination(valid, target_date)
    contam_topn_count, contam_topn_details = detect_contamination(valid[:TOP_N_FOR_GPT], target_date)

    # 5. Build retrieved_metadata for full top-K audit
    retrieved_metadata_topk = [
        {
            "chunk_id": c.get("chunk_id"),
            "source_pdf": c.get("source_pdf"),
            "effective_date": c.get("effective_date"),
            "superseded_on": c.get("superseded_on"),
        }
        for c in valid[:TOP_K]
    ]

    # TRCR = contaminated chunks / total retrieved at each level
    trcr_topk = contam_topk_count / min(TOP_K, len(valid)) if valid else 0
    trcr_topn = contam_topn_count / min(TOP_N_FOR_GPT, len(valid)) if valid else 0

    if not valid:
        return ("(No chunks retrieved)", {}, target_date,
                retrieved_metadata_topk, contam_topk_count, contam_topk_details,
                contam_topn_count, contam_topn_details, trcr_topk, trcr_topn)

    # 6. GPT-4 answer (identical prompt, model, temperature)
    answer, sources = answer_with_gpt(query, valid[:TOP_N_FOR_GPT])
    return (answer, sources, target_date,
            retrieved_metadata_topk, contam_topk_count, contam_topk_details,
            contam_topn_count, contam_topn_details, trcr_topk, trcr_topn)


def check_keywords(answer, expected_keywords):
    """Check which expected keywords appear in the answer (case-insensitive).
    Identical to run_eval.py."""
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
    with open(TEST_FILE, "r") as f:
        test_cases = json.load(f)

    print(f"📋 Loaded {len(test_cases)} test cases from {TEST_FILE}")
    print(f"🏷️  MODE: ABLATION — Temporal filtering OFF")
    print(f"   Index: supersession_index.faiss ({index.ntotal} vectors)")
    print(f"   Top-K: {TOP_K} | Top-N for GPT: {TOP_N_FOR_GPT}\n")
    print("=" * 80)

    results = []
    total_found = 0
    total_expected = 0
    total_contaminated_topk = 0
    total_contaminated_topn = 0

    for idx, case in enumerate(test_cases):
        question = case["question"]
        expected = case["expected_keywords"]

        print(f"\n🔍 Test {idx+1}/{len(test_cases)}: {question}")

        # Run pipeline (no temporal filtering)
        (answer, sources, target_date,
         retrieved_meta, contam_topk, contam_topk_details,
         contam_topn, contam_topn_details, trcr_topk, trcr_topn) = \
            run_single_query(question)

        # Check keywords
        found, missing = check_keywords(answer, expected)
        coverage = len(found) / len(expected) if expected else 0

        total_found += len(found)
        total_expected += len(expected)
        total_contaminated_topk += contam_topk
        total_contaminated_topn += contam_topn

        # Display results
        if target_date:
            print(f"   📅 Temporal anchor: {target_date.strftime('%B %Y')}")
        print(f"   ✅ Found:   {found}")
        print(f"   ❌ Missing: {missing}")
        print(f"   📊 Coverage: {len(found)}/{len(expected)} ({coverage:.0%})")
        print(f"   🔬 TRCR top-K: {trcr_topk:.0%} ({contam_topk}/{TOP_K} superseded in retrieval)")
        print(f"   🔬 TRCR top-N: {trcr_topn:.0%} ({contam_topn}/{TOP_N_FOR_GPT} superseded in GPT context)")
        if contam_topk > 0:
            print(f"   ⚠️  Contaminated chunks in top-K:")
            for c in contam_topk_details:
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
            "contamination_topk": contam_topk,
            "contamination_topn": contam_topn,
            "contaminated_chunks_topk": contam_topk_details,
            "contaminated_chunks_topn": contam_topn_details,
            "trcr_topk": trcr_topk,
            "trcr_topn": trcr_topn,
            "pipeline": "semantic_no_temporal_filtering",
        })

    # ========================================================================
    # SUMMARY
    # ========================================================================

    overall = total_found / total_expected if total_expected else 0
    n_queries = len(test_cases)
    avg_trcr_topk = sum(r["trcr_topk"] for r in results) / n_queries if n_queries else 0
    avg_trcr_topn = sum(r["trcr_topn"] for r in results) / n_queries if n_queries else 0

    print("\n" + "=" * 80)
    print("📊 ABLATION EVALUATION SUMMARY (Temporal Filtering OFF)")
    print("=" * 80)
    print(f"   Total test cases:       {n_queries}")
    print(f"   Keywords matched:       {total_found}/{total_expected} ({overall:.0%})")
    print(f"   Contaminated (top-K):   {total_contaminated_topk} chunks across all queries")
    print(f"   Contaminated (top-N):   {total_contaminated_topn} chunks across all queries")
    print(f"   Avg TRCR (top-K):       {avg_trcr_topk:.1%}")
    print(f"   Avg TRCR (top-N):       {avg_trcr_topn:.1%}")
    print(f"   Per-question scores:")
    for i, r in enumerate(results):
        emoji = "✅" if r["coverage"] >= 0.6 else "⚠️" if r["coverage"] >= 0.3 else "❌"
        trcr_str = f" | TRCR-K={r['trcr_topk']:.0%} TRCR-N={r['trcr_topn']:.0%}"
        print(f"     {emoji} Q{i+1}: {r['coverage']:.0%}{trcr_str} — {r['question'][:50]}...")
    print("=" * 80)

    # Save full results
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n💾 Ablation results saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
