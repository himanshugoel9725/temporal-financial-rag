# ============================================================================
# Script: fix_superseded_on.py
# Purpose: Update the 'superseded_on' field for document chunks based on
#          versioning information. When a document is superseded by a newer
#          version, this script marks when the old version was superseded
#          by setting 'superseded_on' to the effective_date of the successor.
# ============================================================================

import json
from datetime import datetime
from collections import defaultdict

# Define input and output file paths
# Note: Both point to the same location - this script overwrites the original file
# with updated metadata that includes proper 'superseded_on' timestamps
input_file = "output/supersession_metadata.jsonl"
output_file = "output/supersession_metadata.jsonl"  # overwrite same file

# ============================================================================
# Stage 1: Load and Organize Chunks by Document ID
# ============================================================================
# Read the JSONL file (JSON Lines format - one JSON object per line) and
# organize all chunks by their doc_id. This groups all versions of the same
# document together, which allows us to process document history sequentially.
# Example: doc_id "123" might have 3 versions, all stored together in the dict

# Load all chunks and organize by doc_id
chunks_by_doc = defaultdict(list)
with open(input_file, "r") as f:
    for line in f:
        # Each line is a complete JSON object representing a single chunk
        # Parse it and group it with other chunks from the same document
        chunk = json.loads(line)
        chunks_by_doc[chunk["doc_id"]].append(chunk)

# ============================================================================
# Stage 2: Update Superseded_on Fields Based on Version History
# ============================================================================
# For each document (identified by doc_id), we now:
# 1. Sort all versions chronologically by their effective_date
# 2. For each older version, set superseded_on to the effective_date of the
#    version that comes immediately after it (the successor)
# 3. For the most recent version (last in sorted list), set superseded_on
#    to None since it's the current active version and not superseded yet
#
# Example: If doc_id "123" has:
#   - Version A: effective_date = 2023-01-01, then superseded_on = 2023-06-01
#   - Version B: effective_date = 2023-06-01, then superseded_on = 2024-01-01
#   - Version C: effective_date = 2024-01-01, then superseded_on = None

# Update superseded_on for each chunk based on effective_date of newer version
for doc_id, chunks in chunks_by_doc.items():
    # Sort chunks of this document chronologically by effective_date
    chunks.sort(key=lambda x: x["effective_date"])
    
    # Process all chunks except the last one (which is the current active version)
    for i in range(len(chunks) - 1):
        # Set superseded_on to the effective_date of the next version
        # This indicates when this document version was superseded
        chunks[i]["superseded_on"] = chunks[i + 1]["effective_date"]
    
    # The most recent version has no supersession date (it's still active)
    chunks[-1]["superseded_on"] = None  # last chunk is active

# ============================================================================
# Stage 3: Flatten and Save Updated Metadata
# ============================================================================
# Now we have a nested structure (dict of doc_id -> list of chunks) with
# updated superseded_on fields. We need to flatten this back into a JSONL
# file (one JSON object per line) and write it out. This overwrites the
# original file with the updated version that includes complete versioning info.

# Flatten and save
with open(output_file, "w") as f:
    # Iterate through all document groups
    for chunk_list in chunks_by_doc.values():
        # For each chunk in the document's version history
        for chunk in chunk_list:
            # Write as JSON object on a single line (JSONL format)
            f.write(json.dumps(chunk) + "\n")

# ============================================================================
# Completion Message
# ============================================================================
# Print confirmation that the update was successful
print("✅ superseded_on fields updated.")
