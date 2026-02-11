# src/query_enhanced_temporal.py
"""
Enhanced Temporal-Aware RAG (Retrieval-Augmented Generation) System

This is a sophisticated semantic search system that combines:
1. **Semantic Similarity**: Uses OpenAI embeddings to find conceptually related documents
2. **Temporal Intelligence**: Understands document validity periods (effective dates, supersessions)
3. **Point-in-Time Queries**: Supports "as of [date]" queries to retrieve what was valid at that moment
4. **Smart Date Detection**: Parses natural language to extract temporal anchors

Key Differences from Basic Search:
- Considers document lifecycle (when it became valid, when it was superseded)
- Handles "as of today" vs "as of June 2023" queries differently
- Returns only documents that were actually valid at the specified time
- Skips documents that had been superseded before the query date

Example Queries:
- "What was the policy as of January 2023?" → Returns docs effective before Jan 2023, not yet superseded
- "Current regulations" → Returns active documents as of today
- "2024 updates" → Extracts 2024 temporal anchor, returns docs valid in 2024
- "What changed?" → Time-neutral, returns most recent/relevant documents

Workflow:
1. User enters a question that may include a temporal context
2. Detect temporal anchor (e.g., "as of June 2023") from the query
3. Convert query to embedding using OpenAI
4. Search FAISS index for top-k semantically similar chunks
5. Filter results by temporal validity at the specified time
6. Return and display valid results with full metadata
"""

# ============================================================================
# IMPORTS - Essential dependencies for temporal semantic search
# ============================================================================

import os  # Access environment variables and file system operations
import json  # Parse JSONL metadata files
import faiss  # Facebook AI Similarity Search - fast vector index library
import numpy as np  # Numerical computing - handle embeddings and arrays
from datetime import datetime  # Work with dates and timestamps
from dateutil import parser  # Parse natural language dates (e.g., "June 2023")
from tqdm import tqdm  # Progress bars for long-running operations
from dotenv import load_dotenv  # Load environment variables from .env file
from openai import OpenAI  # OpenAI API client for embeddings


# ============================================================================
# ENVIRONMENT & API SETUP - Initialize OpenAI client with credentials
# ============================================================================

# Load environment variables from .env file in the project root
# This file contains sensitive credentials like OPENAI_API_KEY
load_dotenv()

# Initialize the OpenAI client with API credentials
# The API key is retrieved from the environment variable (loaded by load_dotenv)
# This client is used to call OpenAI's embedding API
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ============================================================================
# FILE PATHS - Configuration for FAISS index and metadata locations
# ============================================================================

# Path to the FAISS index file created by index_chunks.py
# This binary file contains:
# - All 1536-dimensional embeddings for every document chunk
# - Indexed structure optimized for fast similarity search
# - Can search millions of vectors in milliseconds
INDEX_PATH = "output/temporal_index.faiss"

# Path to the metadata JSONL file corresponding to the FAISS index
# Each line contains JSON with critical temporal and content information:
# - chunk_id: unique identifier for the chunk
# - text: the actual text content of the chunk
# - effective_date: when the document became valid/active
# - superseded_by: information about what replaced this document
# - status: document status (active, archived, superseded, draft)
# - category: classification/topic of the document
# - source: where the document came from
# Position in file = position in FAISS index (metadatas[i] ↔ embeddings[i])
METADATA_PATH = "output/index_metadata.jsonl"


# ============================================================================
# PHASE 1: INITIALIZATION - Load FAISS index and metadata into memory
# ============================================================================

print("🔧 Loading FAISS index and metadata...")

# Read the pre-built FAISS index from disk
# This index contains all chunk embeddings and is ready for similarity search
# Searching is very fast because FAISS uses optimized algorithms
index = faiss.read_index(INDEX_PATH)

# Load all metadata from the JSONL file into a Python list
# List comprehension reads each line and parses it as JSON
# This maintains perfect 1-to-1 correspondence:
# metadata[i] = metadata for the embedding at FAISS index position i
# Later, when FAISS returns index i, we look up metadata[i] for context
with open(METADATA_PATH, "r") as f:
    metadata = [json.loads(line) for line in f]


# ============================================================================
# HELPER FUNCTION 1: Convert text to embedding using OpenAI API
# ============================================================================

def get_embedding(text):
    """
    Convert text to a semantic embedding using OpenAI's embedding API.
    
    The embedding is a 1536-dimensional vector that captures the semantic
    meaning of the text. Text with similar meanings will have embeddings
    that are close together in vector space, allowing us to measure
    semantic similarity using distance metrics.
    
    Args:
        text (str): The text to convert to an embedding
        
    Returns:
        list: A 1536-dimensional embedding vector representing the text's semantic meaning
        
    Note:
        Uses "text-embedding-ada-002" model for high-quality embeddings.
        Each API call is relatively fast (< 1 second) and costs very little.
    """
    # Call OpenAI's embeddings API
    # model: which embedding model to use
    # input: the text to embed (can also be a list of texts for batching)
    response = client.embeddings.create(
        model="text-embedding-ada-002",
        input=[text]
    )
    # Extract the embedding vector from the response
    # response.data[0] is the first result
    # .embedding is the actual vector of 1536 numbers
    return response.data[0].embedding


# ============================================================================
# HELPER FUNCTION 2: Detect temporal anchor from natural language query
# ============================================================================

def detect_temporal_anchor(query: str):
    """
    Extract a temporal reference point from a user's natural language query.
    
    This function looks for explicit or implicit date references in the query
    to determine what point-in-time the user is asking about. This enables
    document validity checking - we can filter results to only those that
    were valid at the specified time.
    
    Supported Query Patterns:
    - "as of today" / "currently" → today's date
    - "as of January 2023" → January 2023
    - "in 2024" → sometime in 2024
    - Implicit dates in text (fuzzy parsing)
    
    Args:
        query (str): The user's natural language question
        
    Returns:
        datetime.datetime object representing the temporal anchor, or
        None if no temporal reference is detected in the query
        
    Note:
        Uses dateutil.parser.parse() with fuzzy=True to handle various
        date formats that users might write naturally (e.g., "June 2023",
        "June 15, 2023", "2023-06-15", etc.)
    """
    # Convert query to lowercase for pattern matching
    query = query.lower()
    
    # Check for explicit "as of today" or "currently" patterns
    # These indicate the user wants documents valid as of today
    if "as of today" in query or "currently" in query:
        return datetime.today()
    
    try:
        # Pattern 1: Look for "as of <date>" format
        # Example: "What was the policy as of June 2023?"
        if "as of" in query:
            # Split on "as of" and extract the words after it
            # Take up to 3 words (e.g., "June 2023" = 2 words)
            as_of_phrase = query.split("as of")[1].strip().split(" ")[0:3]
            # Use dateutil's fuzzy parser to understand the date
            # fuzzy=True means it will extract dates even from partial text
            return parser.parse(" ".join(as_of_phrase), fuzzy=True)
        
        # Pattern 2: Look for "in <time period>" format
        # Example: "What changed in 2024?"
        elif "in" in query:
            # Split on "in" and extract the words after it
            # Take up to 3 words (e.g., "2024" = 1 word, "June 2023" = 2 words)
            in_phrase = query.split("in")[1].strip().split(" ")[0:3]
            # Parse the extracted phrase as a date
            return parser.parse(" ".join(in_phrase), fuzzy=True)
    
    # If parsing fails for any reason, silently continue
    except Exception:
        return None
    
    # If no pattern matched and parsing failed, return None
    # This means it's a time-neutral query
    return None


# ============================================================================
# HELPER FUNCTION 3: Check if a document was valid at a specific point in time
# ============================================================================

def is_temporally_valid(chunk, anchor_date):
    """
    Determine if a document chunk was valid at a specific point in time.
    
    For point-in-time queries (e.g., "as of June 2023"), we need to check:
    1. Was the document already effective at that date?
    2. Had it been superseded before that date?
    
    A document is valid at a point in time if:
    - Its effective_date is on or before the anchor_date, AND
    - It hasn't been superseded before the anchor_date (or never superseded)
    
    This ensures users see the exact documents that were applicable
    at the requested point in time, which is critical for regulatory,
    legal, and historical accuracy.
    
    Args:
        chunk (dict): Metadata for a document chunk containing:
            - effective_date: when the document became valid
            - superseded_by: dict with supersession date if applicable
            - status: current document status
        anchor_date (datetime or None): The point-in-time to check validity at.
            None means time-neutral query (no temporal filtering)
            
    Returns:
        bool: True if the chunk is valid at the anchor_date, False otherwise
        
    Logic Examples:
    - Chunk effective 2023-01-01, no supersession, anchor 2023-06-01 → True
    - Chunk effective 2023-06-01, superseded 2023-12-01, anchor 2023-06-15 → True
    - Chunk effective 2023-09-01, anchor 2023-06-01 → False (not effective yet)
    - Chunk effective 2023-01-01, superseded 2023-06-01, anchor 2023-08-01 → False (superseded)
    """
    try:
        # Parse the effective_date from the chunk
        # This is when the document became valid
        effective = parser.parse(chunk.get("effective_date", ""), fuzzy=True)
        
        # Get supersession information (if the document was replaced)
        superseded_by = chunk.get("superseded_by")
        
        # Get the current status of the document
        status = chunk.get("status", "").lower()
    
    except Exception:
        # If we can't parse dates, mark as invalid to be safe
        return False
    
    # If a temporal anchor was detected in the query
    if anchor_date:
        # Check 1: Document must not have become effective AFTER the anchor date
        # If effective_date is after anchor_date, document wasn't valid yet
        if effective > anchor_date:
            return False
        
        # Check 2: Document must not have been superseded BEFORE the anchor date
        # If it was superseded before the anchor point, it wasn't valid
        if superseded_by:
            try:
                # Extract the supersession date
                sup_date = parser.parse(superseded_by.get("date", ""), fuzzy=True)
                # If superseded before anchor date, this version was no longer valid
                if sup_date < anchor_date:
                    return False
            except Exception:
                # If we can't parse supersession date, assume it's not superseded
                pass
        
        # If we got here, document was effective before anchor and not superseded
        return True
    
    else:
        # If no temporal anchor (time-neutral query), include the document
        # No temporal filtering needed, show based on semantic relevance alone
        return True


# ============================================================================
# MAIN SEARCH FUNCTION - Execute semantic search with temporal filtering
# ============================================================================

def search(query, k=10):
    """
    Execute a semantically-aware temporal search.
    
    This function:
    1. Detects temporal context from the user's query
    2. Converts the query to an embedding
    3. Searches FAISS for the k most semantically similar chunks
    4. Filters results to only include temporally valid documents
    5. Returns the filtered results
    
    Args:
        query (str): The user's natural language question
        k (int): Number of candidates to retrieve from FAISS before temporal filtering
                 Default is 10. Higher k helps avoid missing results due to filtering.
                 
    Returns:
        list: Filtered list of document chunks that:
              - Are semantically similar to the query, AND
              - Were valid at the temporal anchor point (if specified)
    """
    # Step 1: Extract temporal anchor from the query
    # Returns a datetime if "as of" or "in" is detected, else None
    anchor = detect_temporal_anchor(query)
    
    # Display what temporal context was detected
    # Shows user what their query was interpreted as
    print(f"\n⏳ Time filter: {anchor.strftime('%B %Y') if anchor else 'none'}")

    # Step 2: Convert query to embedding
    # This transforms the natural language question into a 1536-dim vector
    # that captures its semantic meaning
    query_embedding = get_embedding(query)
    
    # Convert embedding to numpy array in float32 format (required by FAISS)
    # Reshape to (1, 1536) - FAISS expects shape (num_queries, embedding_dim)
    query_vector = np.array(query_embedding).astype("float32").reshape(1, -1)
    
    # Step 3: Search FAISS index for k nearest neighbors
    # D: distances from query to each result (lower = more similar)
    # I: indices of the k most similar chunks in the FAISS index
    D, I = index.search(query_vector, k)

    # Step 4: Filter results by temporal validity
    filtered = []
    
    # Iterate through the k candidates returned by FAISS
    for i in I[0]:
        # Skip invalid indices (FAISS returns -1 for unfilled slots)
        if i == -1:
            continue
        
        # Get the metadata for this chunk
        # This contains effective_date, superseded_by, and other info
        chunk = metadata[i]
        
        # Check if this chunk is temporally valid at the anchor date
        if is_temporally_valid(chunk, anchor):
            # Add to filtered results
            filtered.append(chunk)

    return filtered


# ============================================================================
# PHASE 2: INTERACTIVE QUERY LOOP - Main user interface
# ============================================================================

# Infinite loop for interactive search
# Users can search multiple times until typing "exit"
while True:
    # Prompt the user for a query
    # The prompt explains they can type 'exit' to quit
    query = input("\n📝 Enter your question (or type 'exit' to quit): ")
    
    # Check for exit condition
    if query.lower() == "exit":
        print("👋 Exiting.")
        break

    # Execute the search with temporal filtering
    results = search(query)
    
    # ========================================================================
    # DISPLAY RESULTS
    # ========================================================================
    
    # Check if any results survived the temporal filter
    if not results:
        # No results matched - either no semantic matches or all failed temporal filter
        print("⚠️ No results matched the time filter. Try rephrasing your query.")
    else:
        # Display the top results to the user
        print("\n🔎 Top Results:")
        
        # Loop through up to 5 results
        # (Could display all, but 5 is usually sufficient and readable)
        for chunk in results[:5]:
            # Visual separator between results
            print("\n---")
            
            # Display the unique chunk identifier
            print(f"📄 Chunk ID: {chunk.get('chunk_id')}")
            
            # Display when the document became effective
            print(f"📅 Effective Date: {chunk.get('effective_date')}")
            
            # Display the document category/classification
            print(f"📘 Category: {chunk.get('category')}")
            
            # Display the current status (active, archived, superseded, etc.)
            print(f"📄 Status: {chunk.get('status')}")
            
            # Display the source/origin of the document
            print(f"📑 Source: {chunk.get('source')}")
            
            # Display the first 500 characters of the chunk text
            # Truncated with "..." to keep output readable
            # Users can request full text if interested
            print(f"🔹 Text:\n{chunk.get('text')[:500]}...")
