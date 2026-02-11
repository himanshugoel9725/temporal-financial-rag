# src/query_supersession_aware.py

"""
Advanced Temporal RAG: Supersession-Aware Semantic Search

This script implements the most sophisticated search system in the pipeline.
It combines three powerful capabilities:

1. **SEMANTIC SIMILARITY**: Uses OpenAI embeddings to find conceptually related documents
2. **TEMPORAL VALIDITY**: Checks if documents were effective at a specific point in time
3. **SUPERSESSION AWARENESS**: Excludes documents that were replaced/superseded

KEY CONCEPTS:

Supersession:
    A document is "superseded" when it's replaced by a newer version.
    Example: "Policy v1.0 (effective 2023-01-01, superseded 2023-06-01)"
             → Not valid after 2023-06-01
             → We should return "Policy v2.0" instead
    
Effective Date Range:
    Each document has:
    - effective_from: When it became valid
    - superseded_on: When it was replaced (None if still active)
    Valid time window = [effective_from, superseded_on)
    
Point-in-Time Queries:
    "What was the regulation in March 2023?"
    → Return documents efficient_from ≤ March 2023
    → AND superseded_on > March 2023 (or None)
    → This ensures we show the right version that was in use

ADVANTAGES OVER BASIC SEARCH:
    - Handles document versioning correctly
    - Shows the right version based on when it was in effect
    - Prevents returning outdated regulations/policies
    - Supports "as of [date]" queries accurately

WORKFLOW:
    1. User enters a question (optionally with temporal context)
    2. Extract temporal anchor from query (if "as of [date]" is present)
    3. Convert question to embedding using OpenAI API
    4. Search FAISS index for top-k most semantically similar chunks
    5. Filter results:
       a. Check if chunk's effective_from ≤ query_time
       b. Check if chunk's superseded_on is None OR > query_time
       c. Only show chunks that pass both checks
    6. Display top 5 valid results with metadata
"""

# ============================================================================
# IMPORTS - Essential dependencies for temporal semantic search
# ============================================================================

import json  # Parse and serialize JSON/JSONL files
import os  # Access environment variables and file system
import faiss  # Facebook AI Similarity Search - fast vector index library
import numpy as np  # Numerical computing - handle embedding vectors
from tqdm import tqdm  # Progress bars for long-running operations (imported but not used here)
from dotenv import load_dotenv  # Load environment variables from .env file
from dateutil import parser as date_parser  # Parse natural language dates with fuzzy matching
from openai import OpenAI  # OpenAI API client for generating embeddings
import re  # Regular expressions (imported but primarily using dateutil instead)
from datetime import datetime  # Handle datetime objects and comparisons


# ============================================================================
# ENVIRONMENT & API SETUP - Initialize OpenAI API credentials
# ============================================================================

# Load environment variables from .env file
# This file should contain OPENAI_API_KEY for API authentication
load_dotenv()

# Initialize the OpenAI client
# The client automatically uses the OPENAI_API_KEY environment variable for authentication
# If not found, it will raise an error prompting you to set the API key
client = OpenAI()


# ============================================================================
# FILE PATHS - Configuration for FAISS index and temporal metadata
# ============================================================================

# Path to the FAISS index file
# This is a binary file created by index_chunks.py containing:
# - All 1536-dimensional embeddings for every document chunk
# - Optimized index structure for fast similarity search
# - Allows searching millions of documents in milliseconds
INDEX_PATH = "output/temporal_index.faiss"

# Path to the metadata JSONL file (one chunk metadata per line)
# Each line contains critical temporal information:
# - chunk_id: unique identifier for the chunk
# - text: the actual document text
# - effective_from: when the document became valid (required for temporal filtering)
# - superseded_on: when the document was replaced (None if still active)
# - status: document status (active, archived, superseded, draft)
# Position in file = position in FAISS index (metadata[i] ↔ embeddings[i])
# This file is created by prepare_temporal_chunks.py with extracted dates
META_PATH = "output/temporal_chunks.jsonl"


# ============================================================================
# PHASE 1: INITIALIZATION - Load FAISS index and metadata
# ============================================================================

print("🔧 Loading FAISS index and metadata...")

# Read the pre-built FAISS index from disk
# This index contains all chunk embeddings and is ready for similarity search
index = faiss.read_index(INDEX_PATH)

# Load all metadata from the JSONL file into memory
# Each line is a JSON object representing one chunk's metadata
# We store these in a list maintaining 1-to-1 correspondence with FAISS index
metadata = []
with open(META_PATH, "r") as f:
    for line in f:
        # Parse each JSON line and add to metadata list
        metadata.append(json.loads(line))


# ============================================================================
# HELPER FUNCTION 1: Convert query text to embedding using OpenAI
# ============================================================================

def get_query_embedding(query: str) -> list:
    """
    Convert a user's natural language query to a semantic embedding.
    
    The embedding is a 1536-dimensional vector representing the semantic
    meaning of the query. This vector can be compared against chunk embeddings
    in the FAISS index to find semantically similar documents.
    
    Args:
        query (str): The user's question or search query
        
    Returns:
        list: A 1536-dimensional embedding vector
        
    Note:
        Uses "text-embedding-ada-002" model.
        Each call costs money based on token usage.
        Consider caching for repeated queries.
    """
    # Call OpenAI's embedding API using the new client syntax (openai>=1.0.0)
    response = client.embeddings.create(
        input=[query],
        model="text-embedding-ada-002"
    )
    # Extract the embedding from the response
    # response.data[0].embedding is a list of 1536 numbers
    return response.data[0].embedding


# ============================================================================
# HELPER FUNCTION 2: Extract temporal anchor from query
# ============================================================================

def extract_datetime_from_query(query: str) -> datetime | None:
    """
    Attempt to parse a temporal anchor from the user's query.
    
    This function tries to extract a specific date/time the user is asking about.
    This enables "point-in-time" queries like "What was the policy in June 2023?"
    
    Supported Query Patterns:
    - "as of March 2023"
    - "in 2024"
    - "31 December 2023"
    - "What changed on 2023-06-15?"
    - "currently" (interpreted as today)
    
    Args:
        query (str): The user's natural language query
        
    Returns:
        datetime.datetime: The extracted date, or
        None: If no valid date could be extracted
        
    Note:
        Uses dateutil's fuzzy parser which is very forgiving.
        If parsing fails, returns None (treated as time-neutral query).
        Default year is 2023 if ambiguous (e.g., "March" without year).
    """
    try:
        # Parse the entire query string as a date
        # fuzzy=True means:
        #   - Extract dates even if surrounded by other text
        #   - Be lenient with formatting (different separators, spacing)
        #   - Don't require all date components
        # default=datetime(2023, 1, 1) means:
        #   - If only month is found, assume 2023 and January as defaults
        #   - This avoids ambiguity for "March" (which March?)
        return date_parser.parse(query, fuzzy=True, default=datetime(2023, 1, 1))
    
    except Exception:
        # If parsing fails for any reason, return None
        # Could happen for: nonsense input, dates too far in future/past, etc.
        return None


# ============================================================================
# HELPER FUNCTION 3: Check if document was valid at a specific point in time
# ============================================================================

def is_valid_in_time_range(meta: dict, query_time: datetime) -> bool:
    """
    Determine if a document chunk was valid (in effect) at a specific point in time.
    
    For accurate point-in-time queries, we need to check:
    1. Is the document's effective_from date before (or on) the query time?
    2. If the document was superseded, is the supersession date after the query time?
    
    A document is valid at query_time if:
    - effective_from ≤ query_time (document is already in effect)
    - AND (superseded_on is None OR superseded_on > query_time)
      (document hasn't been superseded yet, or was superseded after query_time)
    
    Args:
        meta (dict): The chunk's metadata containing:
            - effective_from: ISO 8601 date string when document became valid
            - superseded_on: ISO 8601 date string when document was replaced (or None)
        query_time (datetime.datetime): The point in time to check validity
        
    Returns:
        bool: True if the document was valid at query_time, False otherwise
        
    EXAMPLES:
    
    Example 1: Active document
        Policy v1.0: effective_from=2023-01-01, superseded_on=None
        Query: "as of June 2023"
        Result: True (policy is in effect and never superseded)
    
    Example 2: Superseded before query time
        Policy v1.0: effective_from=2023-01-01, superseded_on=2023-06-01
        Query: "as of August 2023"
        Result: False (superseded on 2023-06-01, which is before August 2023)
    
    Example 3: Not yet effective at query time
        Policy v2.0: effective_from=2023-09-01, superseded_on=None
        Query: "as of June 2023"
        Result: False (Policy v2.0 only exists from Sept 2023)
    
    Example 4: Valid in the middle of its lifecycle
        Policy v1.0: effective_from=2023-01-01, superseded_on=2023-09-01
        Query: "as of June 2023"
        Result: True (June 2023 is between Jan 2023 and Sept 2023)
    """
    # Extract start and end dates from metadata
    start_str = meta.get("effective_from")
    end_str = meta.get("superseded_on")

    try:
        # Parse string dates to datetime objects
        # If string is missing, set to None
        start = date_parser.parse(start_str) if start_str else None
        end = date_parser.parse(end_str) if end_str else None
    
    except Exception:
        # If we can't parse the dates, mark as invalid to be safe
        # Better to exclude uncertain documents than include wrong ones
        return False

    # CHECK 1: If superseded_on exists, document must not have been superseded yet
    # If query_time >= superseded_on, the document is no longer valid
    # Example: superseded on 2023-06-01, query asks about 2023-08-01 → invalid
    if end and query_time >= end:
        return False

    # CHECK 2: If effective_from exists, document must already be in effect
    # If query_time < effective_from, document isn't valid yet
    # Example: effective from 2023-09-01, query asks about 2023-06-01 → invalid
    if start and query_time < start:
        return False

    # If both checks pass (or no dates to check), document is valid
    return True


# ============================================================================
# HELPER FUNCTION 4: Semantic search in FAISS index
# ============================================================================

def semantic_search(query_embedding, top_k=10):
    """
    Search the FAISS index for the k most semantically similar chunks.
    
    FAISS (Facebook AI Similarity Search) uses optimized algorithms to find
    the nearest neighbors to the query embedding in the high-dimensional
    vector space. This is MUCH faster than comparing against all documents.
    
    Args:
        query_embedding (list): The 1536-dimensional embedding of the query
        top_k (int): Number of candidates to retrieve (default 10)
                     Higher k means more candidates before temporal filtering,
                     Lower k is faster but might miss valid results
        
    Returns:
        tuple: (indices, distances) where:
            - indices: Array of FAISS index positions of k nearest chunks
            - distances: Array of L2 distances (lower = more similar)
                         Distance 0 = identical, higher = less similar
        
    Note:
        Returns exactly k results (or fewer if index has < k documents).
        We retrieve more candidates (k=20) and then filter temporally.
    """
    # Convert embedding list to numpy array in float32 format (required by FAISS)
    # Reshape to (1, 1536) - FAISS requires shape (num_queries, embedding_dim)
    query_vector = np.array([query_embedding]).astype("float32")
    
    # Search FAISS index for nearest neighbors
    # Returns distances (L2 metric) and indices
    distances, indices = index.search(query_vector, top_k)
    
    # Return just the first row (since we have 1 query)
    # indices[0] = the indices of k most similar chunks
    # distances[0] = the distances for those chunks
    return indices[0], distances[0]


# ============================================================================
# PHASE 2: INTERACTIVE QUERY LOOP - Main user interface
# ============================================================================

# Infinite loop for interactive search
while True:
    # Prompt user for input
    query = input("\n📝 Enter your question (or type 'exit' to quit): ")
    
    # Check for exit condition
    if query.lower() in ["exit", "quit"]:
        print("👋 Exiting.")
        break

    
    # ========================================================================
    # STEP 1: Extract temporal context from query
    # ========================================================================
    
    # Try to extract a temporal anchor (date) from the query
    # Returns datetime if successful, None if no date found
    query_time = extract_datetime_from_query(query)
    
    # Display what temporal context was detected
    if query_time:
        # Query included a date, show the extracted date
        print(f"\n⏳ Time filter: {query_time.strftime('%B %Y')}")
    else:
        # No temporal context found, search is time-neutral
        print("\n⏳ Time filter: none")

    
    # ========================================================================
    # STEP 2: Search FAISS index for semantically similar chunks
    # ========================================================================
    
    # Convert the query to an embedding
    query_emb = get_query_embedding(query)
    
    # Search FAISS for top-20 most similar chunks
    # We retrieve 20 (not 5) because we'll filter temporally
    # Some may fail temporal checks, so we need extras to show 5 results
    indices, scores = semantic_search(query_emb, top_k=20)

    
    # ========================================================================
    # STEP 3: Display results with temporal filtering
    # ========================================================================
    
    print("\n🔎 Top Valid Results:")

    # Counter for how many valid results we've displayed
    count = 0
    
    # Iterate through the top candidates from FAISS
    for idx in indices:
        # Get the metadata for this chunk
        chunk = metadata[idx]

        # CHECK TEMPORAL VALIDITY
        # If a temporal anchor was extracted from the query,
        # verify that this chunk was valid at that time
        if query_time and not is_valid_in_time_range(chunk, query_time):
            # This chunk wasn't valid at query_time, skip it
            # Continue to next candidate
            continue

        # If we got here, this chunk is valid (semantically & temporally)
        # Display it to the user
        print(f"""
---
📄 Chunk ID: {chunk.get("chunk_id")}
📅 Effective From: {chunk.get("effective_from")}
🛑 Superseded On: {chunk.get("superseded_on", "—")}
📄 Status: {chunk.get("status")}
🔹 Text:
{chunk.get("text")[:500]}...
""")
        
        # Increment the results counter
        count += 1
        
        # Stop after displaying 5 results (enough for most use cases)
        if count >= 5:
            break

    
    # ========================================================================
    # STEP 4: Handle case where temporal filter excluded all results
    # ========================================================================
    
    # If we didn't find any valid results after temporal filtering,
    # inform the user and suggest they modify their query
    if count == 0:
        print("⚠️ No results matched the time and supersession filters.")
