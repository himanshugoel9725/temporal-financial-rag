# src/prepare_supersession_chunks.py

import json
from collections import defaultdict
from tqdm import tqdm

INPUT_FILE = "output/temporal_chunks.jsonl"
OUTPUT_FILE = "output/supersession_chunks.jsonl"
METADATA_FILE = "metadata/doc_metadata.json"

# Load all chunks
chunks = []
with open(INPUT_FILE, "r") as f:
    for line in f:
        chunks.append(json.loads(line))

# Load doc_metadata.json for cross-document supersession
with open(METADATA_FILE, "r") as f:
    doc_metadata = json.load(f)

# Build metadata lookup: doc_id → metadata entry
meta_lookup = {doc["doc_id"]: doc for doc in doc_metadata}

# Build a lookup: doc_id → list of chunks
doc_chunks = defaultdict(list)
for chunk in chunks:
    doc_chunks[chunk["doc_id"]].append(chunk)

# Build reverse mapping from chunk-level data
superseded_by = {}
for chunk in chunks:
    for superseded_id in chunk.get("supersedes", []):
        superseded_by[superseded_id] = chunk["doc_id"]

# Also build reverse mapping from doc_metadata.json (cross-document supersession)
for doc in doc_metadata:
    if doc.get("superseded_by"):
        for successor_id in doc["superseded_by"]:
            superseded_by[doc["doc_id"]] = successor_id

# Map doc_id → effective_date (from chunks + metadata)
effective_dates = {}
for chunk in chunks:
    effective_dates[chunk["doc_id"]] = chunk.get("effective_date")
for doc in doc_metadata:
    effective_dates[doc["doc_id"]] = doc.get("effective_date")

# Annotate superseded_on for each chunk
for chunk in tqdm(chunks, desc="🔍 Annotating chunks"):
    doc_id = chunk["doc_id"]
    meta = meta_lookup.get(doc_id, {})

    # Priority 1: Direct superseded_on from doc_metadata.json
    if meta.get("superseded_on"):
        chunk["superseded_on"] = meta["superseded_on"]
    # Priority 2: Derive from successor's effective_date
    elif doc_id in superseded_by:
        successor_id = superseded_by[doc_id]
        chunk["superseded_on"] = effective_dates.get(successor_id)
    else:
        chunk["superseded_on"] = None  # still active

# Write enriched chunks
with open(OUTPUT_FILE, "w") as f:
    for chunk in chunks:
        f.write(json.dumps(chunk) + "\n")

superseded_count = sum(1 for c in chunks if c.get("superseded_on") is not None)
print(f"\n✅ Supersession enrichment complete. Saved to: {OUTPUT_FILE}")
print(f"   Total chunks: {len(chunks)}")
print(f"   Chunks with superseded_on: {superseded_count}")
print(f"   Chunks still active: {len(chunks) - superseded_count}")
