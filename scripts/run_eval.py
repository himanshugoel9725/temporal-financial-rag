# scripts/run_eval.py

"""
Automated Evaluation Harness for RAG Pipeline

PURPOSE:
    Runs a set of test queries through the full pipeline:
        Query → Embed → FAISS search → Temporal filter → GPT-4 answer → Keyword check

    This is NOT manual — it automatically calls the same pipeline as query_gpt_answer.py
    and checks if the GPT-4 answer contains expected keywords.

OUTPUT:
    - Per-question: matched/missing keywords + coverage score
    - Overall: total coverage percentage across all test cases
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
        embed → FAISS search → temporal filter → GPT-4 → answer
    """
    # 1. Embed query
    query_emb = get_query_embedding(query)

    # 2. Search FAISS
    D, I = index.search(np.array([query_emb]), k=TOP_K)
    retrieved = [metadata[i] for i in I[0]]

    # 3. Temporal filter
    target_date = extract_date_from_query(query)
    if target_date:
        valid = filter_by_time(retrieved, target_date)
    else:
        valid = retrieved

    if not valid:
        return "(No valid chunks found after temporal filtering)", {}, target_date

    # 4. GPT-4 answer
    answer, sources = answer_with_gpt(query, valid[:TOP_N_FOR_GPT])
    return answer, sources, target_date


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

    for idx, case in enumerate(test_cases):
        question = case["question"]
        expected = case["expected_keywords"]

        print(f"\n🔍 Test {idx+1}/{len(test_cases)}: {question}")

        # Run full pipeline
        answer, sources, target_date = run_single_query(question)

        # Check keywords
        found, missing = check_keywords(answer, expected)
        coverage = len(found) / len(expected) if expected else 0

        total_found += len(found)
        total_expected += len(expected)

        # Display results
        if target_date:
            print(f"   📅 Temporal anchor: {target_date.strftime('%B %Y')}")
        print(f"   ✅ Found:   {found}")
        print(f"   ❌ Missing: {missing}")
        print(f"   📊 Coverage: {len(found)}/{len(expected)} ({coverage:.0%})")
        print(f"\n   💬 Answer preview: {answer[:200]}...")
        print("-" * 80)

        # Store for JSON export
        results.append({
            "question": question,
            "expected_keywords": expected,
            "found_keywords": found,
            "missing_keywords": missing,
            "coverage": coverage,
            "temporal_anchor": target_date.isoformat() if target_date else None,
            "answer": answer,
            "sources": sources,
        })

    # ========================================================================
    # SUMMARY
    # ========================================================================

    overall = total_found / total_expected if total_expected else 0
    print("\n" + "=" * 80)
    print("📊 OVERALL EVALUATION SUMMARY")
    print("=" * 80)
    print(f"   Total test cases:    {len(test_cases)}")
    print(f"   Keywords matched:    {total_found}/{total_expected} ({overall:.0%})")
    print(f"   Per-question scores:")
    for i, r in enumerate(results):
        emoji = "✅" if r["coverage"] >= 0.6 else "⚠️" if r["coverage"] >= 0.3 else "❌"
        print(f"     {emoji} Q{i+1}: {r['coverage']:.0%} — {r['question'][:60]}...")
    print("=" * 80)

    # Save full results
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n💾 Full results saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
