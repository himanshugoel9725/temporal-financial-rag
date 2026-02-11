# scripts/run_baseline_eval.py

"""
Baseline Evaluation: Run the same 7 test queries against the OLD chunking pipeline.

This uses:
    - temporal_index.faiss (13,161 fixed-size chunks from pdfplumber)
    - index_metadata.jsonl (old chunk metadata)

Compare results against the semantic chunking eval (eval_results.json)
to demonstrate improvement for the research paper.
"""

import sys
import os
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
# CONFIGURATION — pointing to OLD baseline files
# ============================================================================

TEST_FILE = "test_queries_eval.json"
INDEX_FILE = "output/temporal_index.faiss"       # OLD: 13,161 fixed-size chunks
META_FILE = "output/index_metadata.jsonl"         # OLD: metadata for fixed-size chunks
RESULTS_FILE = "output/baseline_results.json"

TOP_K = 10
TOP_N_FOR_GPT = 5

client = OpenAI()


# ============================================================================
# LOAD OLD INDEX & METADATA
# ============================================================================

print("🔧 Loading BASELINE FAISS index and metadata...")
print("   (This is the OLD fixed-size chunking pipeline)")
index = load_faiss_index(INDEX_FILE)
metadata = load_metadata(META_FILE)
print(f"   Index: {index.ntotal} vectors | Metadata: {len(metadata)} entries\n")


# ============================================================================
# FUNCTIONS (same logic as run_eval.py)
# ============================================================================

def filter_by_time(chunks, target_date):
    """Keep chunks valid at target_date."""
    return [
        chunk for chunk in chunks
        if chunk.get("superseded_on") is None
        or dateparser.parse(chunk["superseded_on"]) > target_date
    ]


def extract_date_from_query(query):
    """Parse temporal anchor from query."""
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
    """Send query + chunks to GPT-4."""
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
    """Full RAG pipeline for one query using OLD index."""
    query_emb = get_query_embedding(query)
    D, I = index.search(np.array([query_emb]), k=TOP_K)
    retrieved = [metadata[i] for i in I[0]]

    target_date = extract_date_from_query(query)
    if target_date:
        valid = filter_by_time(retrieved, target_date)
    else:
        valid = retrieved

    if not valid:
        return "(No valid chunks found after temporal filtering)", {}, target_date

    answer, sources = answer_with_gpt(query, valid[:TOP_N_FOR_GPT])
    return answer, sources, target_date


def check_keywords(answer, expected_keywords):
    """Check keyword presence in answer."""
    answer_lower = answer.lower()
    found = [kw for kw in expected_keywords if kw.lower() in answer_lower]
    missing = [kw for kw in expected_keywords if kw.lower() not in answer_lower]
    return found, missing


# ============================================================================
# MAIN
# ============================================================================

def main():
    with open(TEST_FILE, "r") as f:
        test_cases = json.load(f)

    print(f"📋 Loaded {len(test_cases)} test cases from {TEST_FILE}")
    print(f"🏷️  MODE: BASELINE (old fixed-size chunks, {index.ntotal} vectors)\n")
    print("=" * 80)

    results = []
    total_found = 0
    total_expected = 0

    for idx, case in enumerate(test_cases):
        question = case["question"]
        expected = case["expected_keywords"]

        print(f"\n🔍 Test {idx+1}/{len(test_cases)}: {question}")

        answer, sources, target_date = run_single_query(question)
        found, missing = check_keywords(answer, expected)
        coverage = len(found) / len(expected) if expected else 0

        total_found += len(found)
        total_expected += len(expected)

        if target_date:
            print(f"   📅 Temporal anchor: {target_date.strftime('%B %Y')}")
        print(f"   ✅ Found:   {found}")
        print(f"   ❌ Missing: {missing}")
        print(f"   📊 Coverage: {len(found)}/{len(expected)} ({coverage:.0%})")
        print(f"\n   💬 Answer preview: {answer[:200]}...")
        print("-" * 80)

        results.append({
            "question": question,
            "expected_keywords": expected,
            "found_keywords": found,
            "missing_keywords": missing,
            "coverage": coverage,
            "temporal_anchor": target_date.isoformat() if target_date else None,
            "answer": answer,
            "sources": sources,
            "pipeline": "baseline_fixed_size"
        })

    overall = total_found / total_expected if total_expected else 0
    print("\n" + "=" * 80)
    print("📊 BASELINE EVALUATION SUMMARY")
    print("=" * 80)
    print(f"   Total test cases:    {len(test_cases)}")
    print(f"   Keywords matched:    {total_found}/{total_expected} ({overall:.0%})")
    print(f"   Per-question scores:")
    for i, r in enumerate(results):
        emoji = "✅" if r["coverage"] >= 0.6 else "⚠️" if r["coverage"] >= 0.3 else "❌"
        print(f"     {emoji} Q{i+1}: {r['coverage']:.0%} — {r['question'][:60]}...")
    print("=" * 80)

    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n💾 Baseline results saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
