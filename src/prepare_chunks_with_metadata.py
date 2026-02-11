# src/prepare_chunks_with_metadata.py
"""
This script enriches PDF text chunks with document-level metadata.

Purpose:
    Takes text chunks created by chunk_documents.py and combines them with metadata
    from a metadata JSON file. This creates a structured dataset where each text chunk
    is associated with document information (ID, status, dates, category, etc.).

Output Format:
    JSONL (JSON Lines) - one JSON object per line, where each object represents:
    - A single text chunk
    - Its associated metadata (doc_id, status, dates, etc.)
    
This structured format is ideal for:
    - Machine learning training (embeddings with labeled metadata)
    - Semantic search systems (chunks with context filters)
    - Document analysis pipelines (tracking chunk provenance)
"""

import os  # Operating system utilities for file/directory operations
import json  # JSON reading/writing for structured data handling
from tqdm import tqdm  # Progress bar for visualizing processing progress

# ============================================================================
# CONFIGURATION PATHS
# ============================================================================

# Directory containing the text chunk files created by chunk_documents.py
# These are .txt files where each line is a chunk from a PDF
CHUNKS_DIR = "output/chunks"

# Path to the metadata JSON file containing document-level information
# This file has entries with fields like doc_id, status, effective_date, etc.
METADATA_PATH = "metadata/doc_metadata.json"

# Output path where the enriched chunks will be saved in JSONL format
# JSONL = JSON Lines (one JSON object per line, newline-delimited)
OUTPUT_PATH = "output/enriched_chunks.jsonl"

# ============================================================================
# STEP 1: LOAD DOCUMENT METADATA
# ============================================================================

# Open and read the metadata JSON file
with open(METADATA_PATH, "r") as f:
    # Convert metadata list into a dictionary for fast lookup
    # Original: [{"source_pdf": "doc1.txt", "doc_id": "123", ...}, ...]
    # Result: {"doc1.txt": {"source_pdf": "doc1.txt", "doc_id": "123", ...}, ...}
    # This allows us to quickly find metadata by filename (O(1) lookup instead of O(n) search)
    doc_metadata = {entry["source_pdf"]: entry for entry in json.load(f)}

# ============================================================================
# STEP 2: PROCESS CHUNKS AND COMBINE WITH METADATA
# ============================================================================

# Open the output JSONL file in write mode
# This file will store one JSON object per chunk, each line is a complete JSON record
with open(OUTPUT_PATH, "w") as out_file:
    
    # Iterate through all files in the chunks directory with a progress bar
    for filename in tqdm(os.listdir(CHUNKS_DIR)):
        
        # Only process .txt files (skip other file types like .hidden, .DS_Store, etc.)
        if not filename.endswith(".txt"):
            continue

        # Look up the metadata for this chunk file
        # Example: filename = "report.txt", doc_metadata["report.txt"] returns the doc's info
        doc_meta = doc_metadata.get(filename)
        
        # Skip this file if no metadata found (data integrity check)
        if not doc_meta:
            # Warn user but don't fail - some files might not have metadata
            print(f"⚠️ Metadata missing for {filename}")
            continue

        # Extract the document ID from the metadata
        # This unique ID will be used to create chunk IDs
        doc_id = doc_meta["doc_id"]

        # Open and read the chunk file line by line
        # Each line in this file contains one text chunk
        with open(os.path.join(CHUNKS_DIR, filename), "r") as chunk_file:
            
            # Enumerate through lines, starting count from 1 (not 0)
            for idx, line in enumerate(chunk_file, start=1):
                
                # Remove leading/trailing whitespace from the chunk
                chunk = line.strip()
                
                # Skip empty lines (lines with only whitespace)
                if not chunk:
                    continue

                # ================================================================
                # STEP 3: CREATE ENRICHED RECORD
                # ================================================================
                # Build a JSON record that combines the text chunk with all metadata
                # This record will have:
                #   - chunk identification info (chunk_id, doc_id, etc.)
                #   - the actual text content
                #   - all document-level metadata (status, dates, category, etc.)
                
                record = {
                    # Unique identifier for this specific chunk
                    # Format: <doc_id>_<chunk_number> (e.g., "DOC-001_042")
                    # Padded to 3 digits so chunk 1 is "001", chunk 42 is "042"
                    "chunk_id": f"{doc_id}_{idx:03}",
                    
                    # Document-level identifier linking this chunk to its source document
                    "doc_id": doc_id,
                    
                    # The actual text content of this chunk
                    "text": chunk,
                    
                    # Sequential chunk number within this document (starts at 1)
                    "chunk_index": idx,
                    
                    # Status of the document (e.g., "active", "archived", "draft", "superseded")
                    # Useful for filtering chunks based on document status
                    "status": doc_meta["status"],
                    
                    # When this document became effective
                    # Useful for temporal filtering and version tracking
                    "effective_date": doc_meta["effective_date"],
                    
                    # Category/classification of the document (e.g., "policy", "regulations", "guidance")
                    # Uses .get() with default "" to handle missing category gracefully
                    "category": doc_meta.get("category", ""),
                    
                    # Date when a transition period ends (if applicable)
                    # Used for time-bound documents with grace periods
                    # Will be None if not specified in metadata
                    "transition_period_end": doc_meta.get("transition_period_end"),
                    
                    # List of document IDs that this document replaces or supersedes
                    # Used to track regulatory/policy versioning and deprecation
                    # Default to empty list if not specified
                    "supersedes": doc_meta.get("supersedes", []),
                    
                    # Original PDF filename for traceability
                    # Allows tracking back to the source document
                    "source_pdf": doc_meta["source_pdf"]
                }

                # ================================================================
                # STEP 4: WRITE TO OUTPUT FILE
                # ================================================================
                # Convert record to JSON string and write it to the output file
                # json.dumps() converts Python dict to JSON string
                # Adding "\n" creates the JSONL format (one JSON object per line)
                # This format allows processing records one at a time without loading entire file
                out_file.write(json.dumps(record) + "\n")
