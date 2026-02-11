# src/query_vanilla.py
"""
Vanilla semantic search query interface (no temporal filtering)

Purpose:
    Accepts a natural language query, converts it to an embedding,
    retrieves top-k most similar chunks from FAISS index,
    and displays their content for use in RAG or analysis.

This version does not apply any date or status filtering — it is pure similarity.

Usage:
    $ python src/query_vanilla.py
"""

import json
import faiss
import numpy as np
import openai
from dotenv import load_dotenv
import os

# Load OpenAI key from .env
load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

# Configuration
INDEX_FILE = "output/temporal_index.faiss"
META_FILE = "output/index_metadata.jsonl"
TOP_K = 5  # Number of chunks to retrieve

# Embedding function using OpenAI
def get_query_embedding(text):
    response = openai.embeddings.create(
        model="text-embedding-ada-002",
        input=text
    )
    return response.data[0].embedding

# Load FAISS index
print("🔧 Loading model and index...")
index = faiss.read_index(INDEX_FILE)

# Load metadata records into memory
with open(META_FILE, "r") as f:
    metadatas = [json.loads(line) for line in f]

# Query loop
while True:
    query = input("\n📝 Enter your query (or type 'exit' to quit): ").strip()
    if query.lower() in ["exit", "quit"]:
        print("👋 Exiting.")
        break

    # Embed the query
    query_embedding = get_query_embedding(query)
    query_vector = np.array([query_embedding], dtype="float32")

    # Search FAISS index
    D, I = index.search(query_vector, TOP_K)

    print(f"\n🔎 Top {TOP_K} results:")
    for rank, idx in enumerate(I[0]):
        result = metadatas[idx]
        print(f"\n--- Result {rank + 1} ---")
        print(f"📄 Chunk ID: {result['chunk_id']}")
        print(f"📅 Effective Date: {result['effective_date']}")
        print(f"📘 Category: {result.get('category', '')}")
        print(f"📄 Status: {result['status']}")
        print(f"📑 Source: {result['source_pdf']}")
        print(f"🔹 Text:\n{result['text']}")
