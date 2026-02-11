# src/prepare_supersession_chunks.py

import json
from collections import defaultdict
from tqdm import tqdm

INPUT_FILE = "output/temporal_chunks.jsonl"
OUTPUT_FILE = "output/supersession_chunks.jsonl"

# Load all chunks
chunks = []
with open(INPUT_FILE, "r") as f:
    for line in f:
        chunks.append(json.loads(line))

# Build a lookup: doc_id → list of chunks
doc_chunks = defaultdict(list)
for chunk in chunks:
    doc_chunks[chunk["doc_id"]].append(chunk)

# Build reverse mapping: which doc is superseded by which
superseded_by = {}
for chunk in chunks:
    for superseded_id in chunk.get("supersedes", []):
        superseded_by[superseded_id] = chunk["doc_id"]

# Map doc_id → earliest effective_date
effective_dates = {
    chunk["doc_id"]: chunk.get("effective_date")
    for chunk in chunks
}

# Annotate superseded_on for each chunk
for chunk in tqdm(chunks, desc="🔍 Annotating chunks"):
    doc_id = chunk["doc_id"]
    if doc_id in superseded_by:
        successor_id = superseded_by[doc_id]
        chunk["superseded_on"] = effective_dates.get(successor_id)
    else:
        chunk["superseded_on"] = None  # still active

# Write enriched chunks
with open(OUTPUT_FILE, "w") as f:
    for chunk in chunks:
        f.write(json.dumps(chunk) + "\n")

print(f"\n✅ Supersession enrichment complete. Saved to: {OUTPUT_FILE}")
