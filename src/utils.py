# src/utils.py

"""
Utility functions for the RAG semantic search system.

This module provides helper functions for:
- Loading FAISS indices from disk
- Loading chunk metadata from JSONL files
- Converting text to embeddings using OpenAI API
- Calculating similarity between vectors
- Formatting chunks for display
"""

# ============================================================================
# IMPORTS - Core dependencies
# ============================================================================

import json  # Parse JSON and JSONL files
import faiss  # FAISS index loading
import numpy as np  # Numerical computing for vector operations
from openai import OpenAI  # OpenAI client for embeddings
import os  # Environment variables
from dotenv import load_dotenv  # Load environment variables


# ============================================================================
# INITIALIZATION - Set up OpenAI client
# ============================================================================

# Load environment variables from .env file
load_dotenv()

# Initialize OpenAI client with API key from environment
# The client will automatically use OPENAI_API_KEY environment variable
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ============================================================================
# FUNCTION 1: Load FAISS index from disk
# ============================================================================

def load_faiss_index(index_path):
    """
    Load a FAISS index from disk.
    
    FAISS (Facebook AI Similarity Search) indices are binary files that contain
    pre-built vector indices optimized for fast similarity search. Rather than
    building the index every time (which is expensive for large datasets), we
    save it once and load it quickly.
    
    Args:
        index_path (str): Path to the FAISS index file (e.g., "output/faiss.index")
        
    Returns:
        faiss.Index: A loaded FAISS index object that can be queried
        
    Raises:
        IOError: If the index file doesn't exist
        Exception: If the index file is corrupted
        
    Example:
        ```python
        index = load_faiss_index("output/faiss.index")
        distances, indices = index.search(query_vector, k=10)
        ```
    """
    # Load the binary FAISS index file from disk
    # This is a fast operation - just reads the binary file into memory
    return faiss.read_index(index_path)


# ============================================================================
# FUNCTION 2: Load metadata from JSONL file
# ============================================================================

def load_metadata(metadata_path):
    """
    Load chunk metadata from a JSONL (JSON Lines) file.
    
    JSONL format stores one JSON object per line. This is useful for large
    datasets because:
    - Can stream/process line-by-line without loading entire file
    - Each line is independent and can be parsed separately
    - More efficient than JSON arrays for large datasets
    
    Metadata contains information about each chunk:
    - text: The actual document content
    - chunk_id: Unique identifier
    - effective_from: When document became valid
    - superseded_on: When document was replaced (None if still active)
    - status: Document status (active, archived, superseded)
    - doc_id: Source document ID
    
    Args:
        metadata_path (str): Path to the JSONL metadata file
        
    Returns:
        list: List of dictionaries, one per chunk
              metadata[i] corresponds to embedding index i in FAISS
        
    Raises:
        IOError: If the file doesn't exist
        json.JSONDecodeError: If a line contains invalid JSON
        
    Example:
        ```python
        metadata = load_metadata("output/supersession_chunks.jsonl")
        chunk_info = metadata[0]  # Get info for first chunk
        print(chunk_info["text"])  # Print the chunk's text
        ```
    """
    # List to store loaded metadata entries
    metadata = []
    
    # Open and read the JSONL file
    with open(metadata_path, "r") as f:
        # Iterate through each line
        for line in f:
            # Strip whitespace and skip empty lines
            line = line.strip()
            if not line:
                continue
            
            # Parse the JSON line and add to metadata list
            try:
                chunk_data = json.loads(line)
                metadata.append(chunk_data)
            except json.JSONDecodeError as e:
                # Log error but continue processing other lines
                print(f"Warning: Failed to parse JSON line: {e}")
                continue
    
    return metadata


# ============================================================================
# FUNCTION 3: Get query embedding using OpenAI API
# ============================================================================

def get_query_embedding(query_text):
    """
    Convert a query text string into a semantic embedding vector.
    
    Embeddings are numerical representations of text that capture semantic
    meaning. Text with similar meanings will have embeddings that are close
    together in vector space. We use these embeddings to:
    - Search the FAISS index for semantically similar documents
    - Measure semantic similarity between any two texts
    - Enable natural language search without keyword matching
    
    The embedding is a 1536-dimensional vector (depending on the model).
    
    Args:
        query_text (str): The text to convert to an embedding
        
    Returns:
        list: A 1536-dimensional embedding vector (list of floats)
        
    Raises:
        ValueError: If query_text is empty
        openai.APIError: If the OpenAI API call fails
        
    API COSTS:
        The text-embedding-ada-002 model is very cheap (~$0.02 per 1M tokens).
        This function makes one API call per query, which typically costs < $0.001.
        
    Example:
        ```python
        query = "What is the interest rate policy?"
        embedding = get_query_embedding(query)
        print(len(embedding))  # Output: 1536 (dimension)
        ```
    """
    # Validate input
    if not query_text or not isinstance(query_text, str):
        raise ValueError("query_text must be a non-empty string")
    
    try:
        # Call OpenAI's embeddings API
        # input: The text to convert (wrapped in list)
        # model: Which embedding model to use
        response = client.embeddings.create(
            input=[query_text],
            model="text-embedding-ada-002"
        )
        
        # Extract the embedding from the response
        # response.data[0].embedding is a list of 1536 numbers
        embedding = response.data[0].embedding
        
        return embedding
    
    except Exception as e:
        # Re-raise with more context
        raise RuntimeError(f"Failed to get embedding: {str(e)}")


# ============================================================================
# FUNCTION 4: Calculate cosine similarity between vectors
# ============================================================================

def cosine_similarity(vec1, vec2):
    """
    Calculate cosine similarity between two embedding vectors.
    
    Cosine similarity measures the angle between two vectors in vector space.
    It ranges from -1 to 1:
    - 1: Vectors point in exactly the same direction (identical meaning)
    - 0: Vectors are perpendicular (no similarity)
    - -1: Vectors point in opposite directions (opposite meaning)
    
    For embeddings, we typically see values between 0 and 1 because embeddings
    are sparse and positive.
    
    This is useful for:
    - Re-ranking search results by semantic similarity
    - Filtering results above a similarity threshold
    - Measuring relevance of candidates
    
    Formula:
        cos(θ) = (A · B) / (||A|| * ||B||)
        Where · is dot product and || || is Euclidean norm
    
    Args:
        vec1 (list or np.ndarray): First vector (e.g., query embedding)
        vec2 (list or np.ndarray): Second vector (e.g., chunk embedding)
        
    Returns:
        float: Cosine similarity score between -1 and 1
        
    Example:
        ```python
        query_emb = get_query_embedding("interest rate")
        chunk_emb = [0.1, 0.2, 0.3, ...]  # An embedding from FAISS
        similarity = cosine_similarity(query_emb, chunk_emb)
        print(f"Similarity: {similarity:.3f}")  # Output: 0.850
        ```
    """
    # Convert to numpy arrays if needed (for mathematical operations)
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    
    # Calculate dot product (sum of element-wise products)
    dot_product = np.dot(vec1, vec2)
    
    # Calculate norms (magnitude of vectors)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    # Avoid division by zero
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    # Calculate cosine similarity
    similarity = dot_product / (norm1 * norm2)
    
    return float(similarity)


# ============================================================================
# FUNCTION 5: Format chunk for display
# ============================================================================

def format_chunk(chunk, max_length=500):
    """
    Format a chunk's metadata and text for display to the user.
    
    This function takes a chunk dictionary and creates a nicely formatted
    string representation for printing. It includes:
    - Chunk ID
    - Effective date range
    - Status
    - Truncated text (first max_length characters)
    
    Args:
        chunk (dict): Chunk metadata dictionary containing:
            - chunk_id: Unique identifier
            - text: The actual chunk text
            - effective_from: When it became valid
            - superseded_on: When it was replaced (or None)
            - status: Document status
        max_length (int): Maximum characters of text to display (default 500)
        
    Returns:
        str: Formatted string ready for printing
        
    Example:
        ```python
        chunk = {
            "chunk_id": "ABC123",
            "text": "Policy text here...",
            "effective_from": "2023-01-01",
            "superseded_on": None,
            "status": "active"
        }
        print(format_chunk(chunk))
        ```
    """
    # Extract metadata
    chunk_id = chunk.get("chunk_id", "N/A")
    text = chunk.get("text", "N/A")
    effective_from = chunk.get("effective_from", "N/A")
    superseded_on = chunk.get("superseded_on", "N/A")
    status = chunk.get("status", "N/A")
    
    # Truncate text if needed
    if len(text) > max_length:
        text = text[:max_length] + "..."
    
    # Format as a readable string with structured output
    formatted = f"""
---
📄 Chunk ID: {chunk_id}
📅 Effective From: {effective_from}
🛑 Superseded On: {superseded_on}
📄 Status: {status}
📝 Text:
{text}
"""
    
    return formatted
