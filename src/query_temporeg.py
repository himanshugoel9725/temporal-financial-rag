# src/query_temporeg.py
"""
Temporal-Aware Semantic Search Query Interface

This script implements a semantic search system that combines:
1. **Semantic Similarity**: Uses OpenAI embeddings to find semantically similar chunks
2. **Temporal Filtering**: Optionally filters results by date/time references in the query

Workflow:
    1. User enters a natural language question
    2. Script converts question to embedding using OpenAI's API
    3. Searches FAISS index for top 10 most semantically similar chunks
    4. Extracts any date/time references from the user's query (e.g., "April 2023")
    5. Filters results to only show chunks that mention the extracted date
    6. Displays matching chunks with rich metadata and context

Use Cases:
    - "What happened in 2023?" → filtration by year
    - "April 2023 updates" → filtration by month and year
    - "Recent changes" → no temporal filter applied
    - "2024 regulations" → show only results mentioning 2024

This approach ensures users get semantically relevant results that also match
their temporal context when explicitly mentioned.
"""

# ============================================================================
# IMPORTS - Essential dependencies for temporal semantic search
# ============================================================================

import os  # Access environment variables (for API keys, file paths)
import json  # Parse JSONL metadata files
import faiss  # Facebook AI Similarity Search - fast vector index library
import numpy as np  # Numerical computing - convert embeddings to numpy arrays
import openai  # OpenAI API client for generating embeddings
from dotenv import load_dotenv  # Load environment variables from .env file
from tqdm import tqdm  # Progress bar for long-running operations
import re  # Regular expressions for parsing dates from natural language queries


# ============================================================================
# ENVIRONMENT SETUP - Load API credentials
# ============================================================================

# Load environment variables from .env file in the project root
# This file contains sensitive credentials like OPENAI_API_KEY
load_dotenv()

# Set the OpenAI API key for authentication
# The key is retrieved from environment variable (loaded by load_dotenv)
# This allows the script to call OpenAI's embedding API
openai.api_key = os.getenv("OPENAI_API_KEY")


# ============================================================================
# FILE PATHS - Configuration for index and metadata locations
# ============================================================================

# Path to the FAISS index file created by index_chunks.py
# This binary file contains:
# - All 1536-dimensional embeddings for each document chunk
# - FAISS index structure optimized for fast similarity search
# - Allows O(log n) or O(sqrt n) time complexity for k-nearest neighbors
INDEX_FILE = "output/temporal_index.faiss"

# Path to the metadata JSONL file corresponding to the FAISS index
# Each line is JSON containing:
# - chunk_id: unique identifier for the chunk
# - text: the actual text content of the chunk
# - effective_date: when the document became effective
# - category: classification/topic of the document
# - status: document status (active, archived, etc.)
# - source: where the document came from
# Position in file corresponds to position in FAISS index
# When FAISS returns index i, look up line i in this file for metadata
META_FILE = "output/index_metadata.jsonl"


# ============================================================================
# PHASE 1: INITIALIZATION - Load FAISS index and metadata
# ============================================================================

print("🔧 Loading FAISS index and metadata...")

# Read the pre-built FAISS index from disk
# This index contains all chunk embeddings and is ready for similarity search
# Searching large indexes is very fast (milliseconds for millions of vectors)
index = faiss.read_index(INDEX_FILE)

# Load all metadata from the JSONL file into memory
# List comprehension reads each line and parses as JSON
# metadatas[i] contains the metadata for the embedding at index position i in FAISS
# This maintains a 1-to-1 correspondence between FAISS index and metadata list
with open(META_FILE, "r") as f:
    metadatas = [json.loads(line) for line in f]


# ============================================================================
# HELPER FUNCTION 1: Convert query text to embedding using OpenAI API
# ============================================================================

def get_query_embedding(query):
    """
    Convert a user query into a semantic embedding using OpenAI's embedding API.
    
    The embedding is a 1536-dimensional vector that captures the semantic meaning
    of the query. This embedding can be compared against chunk embeddings stored
    in the FAISS index to find semantically similar chunks.
    
    Args:
        query (str): The user's natural language question/search text
        
    Returns:
        list: A 1536-dimensional embedding vector representing the query's meaning
        
    Note:
        Uses "text-embedding-3-small" model for cost efficiency.
        Alternative: "text-embedding-ada-002" for slightly better quality.
    """
    # Call OpenAI's embedding API
    # input: the text to convert to an embedding
    # model: which embedding model to use (3-small is fast and cheap)
    response = openai.embeddings.create(
        input=query,
        model="text-embedding-3-small"
    )
    
    # Extract the embedding vector from the response
    # response.data[0] is the first (and only) embedding in the response
    # .embedding is the actual vector of numbers
    return response.data[0].embedding


# ============================================================================
# HELPER FUNCTION 2: Parse dates from natural language queries
# ============================================================================

def extract_year_or_month(text):
    """
    Extract temporal references (year or month-year) from a user query.
    
    This function uses regular expressions to find date patterns that users
    might include in their search queries, allowing for temporal filtering
    of results. For example:
    - "What happened in 2023?" → extracts "2023"
    - "April 2023 updates" → extracts "April 2023"
    - "Recent news" → extracts None (no date mentioned)
    
    Args:
        text (str): The user's query text to search for date patterns
        
    Returns:
        str: The extracted date string (e.g., "2023" or "April 2023"), or
             None if no date patterns are found
    """
    
    # First pattern: Look for Month YYYY format (e.g., "April 2023")
    # \b = word boundary (ensures we match whole words)
    # (January|February|...) = match any month name (case-insensitive)
    # \s+ = one or more whitespace characters
    # (20\d{2}) = exactly 4 digits starting with "20" (years 2000-2099)
    month_year_match = re.search(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(20\d{2})\b",
        text,
        re.IGNORECASE  # Case-insensitive matching for month names
    )
    
    # If we found "Month YYYY", return it (e.g., "April 2023")
    if month_year_match:
        return f"{month_year_match.group(1)} {month_year_match.group(2)}"
    
    # Second pattern: Look for just YYYY format (e.g., "2023")
    # \b = word boundary
    # (20\d{2}) = exactly 4 digits starting with "20"
    year_match = re.search(r"\b(20\d{2})\b", text)
    
    # If we found just a year, return it
    if year_match:
        return year_match.group(1)
    
    # No date patterns found
    return None


# ============================================================================
# PHASE 2: INTERACTIVE QUERY LOOP - Main user interaction
# ============================================================================

# Keep prompting for queries until user types "exit"
while True:
    # Prompt user for input
    print("\n📝 Enter your question (or type 'exit' to quit): ", end="")
    query = input()

    # Check for exit condition
    if query.lower() == "exit":
        print("👋 Exiting.")
        break

    
    # ========================================================================
    # STEP 1: Convert query to embedding and search FAISS index
    # ========================================================================
    
    # Convert the user's question to a semantic embedding
    # This embedding captures the meaning of their question
    query_embedding = get_query_embedding(query)
    
    # Convert the embedding list to a numpy array of shape (1, 1536)
    # FAISS requires float32 format for search operations
    query_vector = np.array([query_embedding], dtype="float32")

    # Search the FAISS index for the k=10 most semantically similar chunks
    # D: Array of distances (L2 distances) from query to each result
    #    Lower distance = higher similarity
    # I: Array of indices pointing to the most similar chunks in FAISS
    #    These indices correspond to line numbers in the metadata JSONL file
    D, I = index.search(query_vector, k=10)

    
    # ========================================================================
    # STEP 2: Extract temporal context from the query
    # ========================================================================
    
    # Try to extract any date/time references from the user's query
    # e.g., "What happened in 2023?" → time_filter = "2023"
    # e.g., "April 2023 updates" → time_filter = "April 2023"
    # e.g., "Recent news" → time_filter = None (no filter applied)
    time_filter = extract_year_or_month(query)
    print(f"\n⏳ Time filter: {time_filter or 'none'}")

    
    # ========================================================================
    # STEP 3: Display top results with optional temporal filtering
    # ========================================================================
    
    print("\n🔎 Top Results:")
    
    # Counter to track how many results we've displayed
    # Used to detect if temporal filter eliminated all results
    results_shown = 0

    # Iterate through the top k results returned by FAISS
    # I[0] contains the indices of the k most similar chunks
    for i in I[0]:
        
        # Safety check: FAISS returns -1 for invalid indices
        # Skip any invalid entries
        if i == -1:
            continue
        
        # Get the metadata for this chunk
        # metadatas[i] contains: text, effective_date, category, status, source, etc.
        m = metadatas[i]

        
        # ====================================================================
        # TEMPORAL FILTER: Only show results that match the extracted date
        # ====================================================================
        
        # If a date was extracted from the query (e.g., "2023" or "April 2023")
        if time_filter:
            # Get the chunk's text content
            text = m.get("text", "")
            
            # Check if the extracted time filter appears in the chunk text
            # If the date doesn't appear in the chunk, skip this result
            # This ensures users only see temporally relevant results
            if time_filter not in text:
                continue  # Skip this chunk - time filter doesn't match
        
        
        # ====================================================================
        # DISPLAY RESULT: Show the chunk and its metadata
        # ====================================================================
        
        # Visual separator between results
        print("\n---")
        
        # Display the chunk's unique identifier (for reference)
        print(f"📄 Chunk ID: {m.get('chunk_id')}")
        
        # Display when the document became effective
        # Useful for understanding document age and applicability
        print(f"📅 Effective Date: {m.get('effective_date')}")
        
        # Display the document category/classification
        # Helps users understand the topic area (e.g., "Regulations", "FAQ", etc.)
        print(f"📘 Category: {m.get('category', '')}")
        
        # Display the document status
        # Indicates if document is active, archived, superseded, etc.
        print(f"📄 Status: {m.get('status', '')}")
        
        # Display the source/origin of the document
        # Helps trace information back to original source
        print(f"📑 Source: {m.get('source')}")
        
        # Display the actual text content of the chunk
        # This is the most important output - the user's answer
        print(f"🔹 Text:\n{m.get('text')}")
        
        # Increment the results counter
        results_shown += 1

    
    # ========================================================================
    # STEP 4: Handle case where temporal filter excluded all results
    # ========================================================================
    
    # If the temporal filter was very restrictive and no results matched,
    # inform the user and suggest they modify their query
    if results_shown == 0:
        print("⚠️ No results matched the time filter. Try rephrasing your query.")

