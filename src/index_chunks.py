# src/index_chunks.py

import json
import os
from tqdm import tqdm
import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

# =============================================================================
# SETUP
# =============================================================================

load_dotenv()
client = OpenAI()  # uses OPENAI_API_KEY from .env automatically

# CHUNK_FILE = "output/enriched_chunks.jsonl"

# CHUNK_FILE = "output/temporal_chunks.jsonl"

# CHUNK_FILE = "output/supersession_chunks.jsonl"
# INDEX_FILE = "output/temporal_index.faiss"
# META_FILE = "output/index_metadata.jsonl"

CHUNK_FILE = "output/supersession_chunks.jsonl"
INDEX_FILE = "output/supersession_index.faiss"
META_FILE = "output/supersession_metadata.jsonl"


# =============================================================================
# EMBEDDING FUNCTIONS
# =============================================================================

# Batch up to 100 chunks per call (OpenAI limit for ada-002)
def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(
        input=texts,
        model="text-embedding-ada-002"
    )
    return [item.embedding for item in response.data]

# =============================================================================
# LOAD CHUNKS
# =============================================================================

chunks = []
with open(CHUNK_FILE, "r") as f:
    for line in f:
        chunks.append(json.loads(line))

# This becomes your index metadata
metadatas = chunks

# =============================================================================
# EMBED IN BATCHES
# =============================================================================

embeddings = []
batch_size = 50

for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding chunks"):
    batch = chunks[i:i + batch_size]
    texts = [chunk["text"] for chunk in batch]
    try:
        batch_embeddings = get_embeddings_batch(texts)
        embeddings.extend(batch_embeddings)
    except Exception as e:
        print(f"❌ Error embedding batch {i}-{i+batch_size}: {e}")

# =============================================================================
# BUILD FAISS INDEX
# =============================================================================

dimension = len(embeddings[0])
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings).astype("float32"))

# =============================================================================
# SAVE TO DISK
# =============================================================================

faiss.write_index(index, INDEX_FILE)

with open(META_FILE, "w") as f:
    for m in metadatas:
        f.write(json.dumps(m) + "\n")

print("✅ Index and metadata saved.")
