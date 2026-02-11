# src/query_gpt_answer.py

"""
Advanced RAG (Retrieval-Augmented Generation) System with GPT-4 Answer Generation

This is the most sophisticated query interface in the pipeline. It combines:
1. **Semantic Search**: Retrieves relevant document chunks using FAISS embeddings
2. **Temporal Filtering**: Filters chunks by effective dates and supersession status
3. **LLM Answer Generation**: Uses GPT-4 to synthesize a comprehensive answer from chunks
4. **Source Citation**: Tracks and returns the source documents used for the answer

WHAT IS RAG (Retrieval-Augmented Generation)?
    Traditional LLMs like GPT-4 have fixed knowledge cutoffs and can hallucinate answers.
    RAG enhances LLMs by:
    - Retrieving relevant document chunks for the user's query
    - Providing these chunks as context to the LLM
    - The LLM generates an answer grounded in the retrieved documents
    - Users know exactly which documents were used (source attribution)

EXAMPLE FLOW:
    User: "What is the current interest rate policy?"
    ↓
    1. Search FAISS for chunks mentioning "interest rate"
    ↓
    2. Filter: Keep only chunks that are not superseded (as of today)
    ↓
    3. Send top 5 chunks + query to GPT-4 with prompt:
       "Use the following documents to answer: ..."
    ↓
    4. GPT-4 synthesizes answer citing [1], [2], etc.
    ↓
    Output: Authoritative answer with sources
    
ADVANTAGES OVER BASIC SEARCH:
    - Answers are complete sentences, not just document snippets
    - LLM synthesizes multiple sources into coherent response
    - Sources are cited, enabling verification
    - Natural language Q&A (no need to search manually)
    - Handles complex questions requiring multiple document references
    
ADVANTAGES OVER BARE GPT-4:
    - No hallucinations (answer is grounded in documents)
    - Can handle documents outside LLM's training data
    - Source attribution (chain of responsibility)
    - Respects document versioning and supersessions
    - Cost-effective (shorter context windows than feeding entire documents)
"""

# ✅ Load environment variables before anything else
from dotenv import load_dotenv
load_dotenv()

# ============================================================================
# IMPORTS - Essential dependencies for RAG system
# ============================================================================

import json  # Parse and serialize JSON files for metadata
import re  # Regular expressions for pattern matching
from openai import OpenAI  # OpenAI API client (for GPT-4 calls)
client = OpenAI()  # Initialize OpenAI client with API key from environment
import faiss  # Facebook AI Similarity Search - vector index for fast retrieval
import numpy as np  # Numerical computing - handle embedding vectors
from tqdm import tqdm  # Progress bars for long-running operations
from dateutil import parser  # Parse dates for temporal filtering
from datetime import datetime  # Date/time operations
from utils import (  # Import utility functions from local utils module
    load_faiss_index,      # Load FAISS index from disk
    load_metadata,         # Load chunk metadata from JSONL file
    get_query_embedding,   # Convert query text to embedding
    cosine_similarity,     # Calculate similarity between vectors
    format_chunk           # Format chunk for display
)


# ============================================================================
# PHASE 1: INITIALIZATION - Load FAISS index and metadata
# ============================================================================

# Load the FAISS index from disk
# This index contains 1536-dimensional embeddings for all document chunks
# and is optimized for fast similarity search
print("🔧 Loading FAISS index and metadata...")
# OLD: index = load_faiss_index("output/faiss.index")
index = load_faiss_index("output/supersession_index.faiss")

# Load the metadata JSONL file
# Each line contains metadata for a chunk including:
# - text: the actual document content
# - chunk_id: unique identifier
# - effective_from: when document became valid
# - superseded_on: when document was replaced (None if still active)
# - status: document status (active, archived, superseded)
# metadata[i] corresponds to index position i in FAISS
# OLD: metadata = load_metadata("output/supersession_chunks.jsonl")

metadata = load_metadata("output/supersession_metadata.jsonl")
# metadata = load_metadata("output/index_metadata.jsonl")

# ============================================================================
# PROMPT ENGINEERING - Template for GPT-4 answer generation
# ============================================================================

# This is the prompt template that will be sent to GPT-4
# Prompt engineering is critical for good RAG results.
# Key elements:
# - System message: Sets the assistant's role (regulatory policy assistant)
# - Context chunks: The retrieved documents that ground the answer
# - User query: The actual question to answer
# - Citation format: [1], [2], etc. to reference specific chunks
GPT_PROMPT = """
You are a helpful assistant. Use the context provided below to answer the user query. 
Cite specific sources as [1], [2], etc. from the provided chunks. Be precise, comprehensive, and avoid guessing.

User Query:
"{query}"

Context Chunks:
{context}

Answer:
"""


# ============================================================================
# HELPER FUNCTION 1: Temporal filtering - Check document validity
# ============================================================================

def filter_by_time(chunks, target_date):
    """
    Filter chunks to only include those that were valid at target_date.
    
    A chunk is valid at target_date if:
    - It has not been superseded (superseded_on is None), OR
    - It was superseded AFTER target_date (superseded_on > target_date)
    
    Args:
        chunks (list): List of chunk metadata dictionaries
        target_date (datetime): The point-in-time to check validity
        
    Returns:
        list: Filtered list containing only temporally valid chunks
        
    EXAMPLE:
        Chunk A: effective_from=2023-01-01, superseded_on=2023-06-01
        Chunk B: effective_from=2023-07-01, superseded_on=None
        
        filter_by_time([A, B], 2023-05-01) → [A] (B not effective yet)
        filter_by_time([A, B], 2023-08-01) → [B] (A already superseded)
    """
    return [
        chunk for chunk in chunks
        # Keep the chunk if it has no supersession date (still active), OR
        # Keep the chunk if it was superseded AFTER the target date
        if chunk["superseded_on"] is None or parser.parse(chunk["superseded_on"]) > target_date
    ]


# ============================================================================
# HELPER FUNCTION 2: Generate answer using GPT-4 with retrieved context
# ============================================================================

def answer_with_gpt(query, relevant_chunks):
    """
    Use GPT-4 to generate a comprehensive, sourced answer.
    
    This function:
    1. Formats retrieved chunks as numbered context [1], [2], etc.
    2. Builds a prompt combining the query and context
    3. Sends to GPT-4 with a regulatory policy system prompt
    4. Returns the generated answer and source mapping
    
    Args:
        query (str): The user's question
        relevant_chunks (list): List of chunk metadata dicts (max 5 recommended)
        
    Returns:
        tuple: (answer_text, sources_dict) where:
            - answer_text: GPT-4's synthesis (one or more paragraphs)
            - sources_dict: Map of [1], [2], etc. to original chunk dicts
            
    WHY GPT-4?
        - Better reasoning and synthesis than GPT-3.5
        - More reliable for complex regulatory documents
        - Better handling of nuance and cross-references
        - Justifies the higher cost through better answer quality
        
    TEMPERATURE SETTING:
        We use temperature=0.2 (low randomness) because:
        - We want consistent, deterministic answers
        - For factual documents (regulations), creativity is harmful
        - Higher temperature = more creative but inconsistent = bad for policy
    """
    # Build formatted context string with citation tags
    context = ""
    sources = {}

    # Iterate through chunks and assign numbers [1], [2], etc.
    for i, chunk in enumerate(relevant_chunks):
        tag = f"[{i+1}]"  # e.g., [1], [2], [3]
        # Add the chunk text prefixed with the tag
        context += f"{tag} {chunk['text']}\n"
        # Store mapping of tag to original chunk for source tracking
        sources[tag] = chunk

    # Format the prompt with the user's query and the context chunks
    prompt = GPT_PROMPT.format(query=query, context=context.strip())

    # Display status to user
    print("✍️ Sending to GPT-4...")

    # Call GPT-4 API using the new client syntax (openai>=1.0.0)
    response = client.chat.completions.create(
        model="gpt-4",  # Use GPT-4 for better reasoning
        messages=[
            # System message: Sets the assistant's role and behavior
            {"role": "system", "content": "You are a regulatory policy assistant."},
            # User message: The prompt with query and context
            {"role": "user", "content": prompt}
        ],
        temperature=0.2  # Low randomness for factual, consistent answers
    )

    # Extract the generated answer from the response
    # response.choices[0].message.content is the assistant's response text
    answer = response.choices[0].message.content
    
    return answer, sources


# ============================================================================
# MAIN FUNCTION - Interactive RAG query loop
# ============================================================================

def main():
    """
    Main interactive loop for RAG-based question answering.
    
    Workflow:
    1. Prompt user for a question
    2. Extract temporal context (if any date mentioned)
    3. Search FAISS for k=10 most similar chunks
    4. Filter by temporal validity
    5. Send top 5 valid chunks to GPT-4
    6. Display generated answer with sources
    """
    
    # Infinite loop until user types "exit"
    while True:
        # ====================================================================
        # STEP 1: Get user query
        # ====================================================================
        
        query = input("\n📝 Enter your question (or type 'exit' to quit): ")
        
        # Check for exit condition
        if query.lower() == "exit":
            print("👋 Exiting.")
            break

        
        # ====================================================================
        # STEP 2: Detect temporal context from query
        # ====================================================================
        
        target_date = None
        
        # Try extracting phrases like "March 2022", "July 2023"
        date_phrase_match = re.search(r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b', query, re.IGNORECASE)
        
        if date_phrase_match:
            date_str = date_phrase_match.group(0)
        else:
            # Fallback: use full query
            date_str = query
        
        try:
            parsed = parser.parse(date_str, fuzzy=True)
            if 1900 < parsed.year < 2100:  # sanity check
                target_date = parsed
                print(f"\n🧪 Parsed Date: {parsed} → Time filter: {target_date.strftime('%B %Y')}")
            else:
                print("\n⚠️ Parsed date out of valid range.")
        except Exception as e:
            print(f"\n⚠️ Failed to parse date: {e}")
        
        if not target_date:
            print("\n⏳ Time filter: none")
        
        # =====================================================================
        # STEP 3: Search FAISS index for semantically similar chunks
        # ====================================================================
        
        # Convert the user's query to an embedding
        # This 1536-dimensional vector represents the semantic meaning
        query_emb = get_query_embedding(query)
        
        # Search the FAISS index for the k=10 most similar chunks
        # D: distances (lower = more similar)
        # I: indices of the k most similar chunks in the index
        D, I = index.search(np.array([query_emb]), k=10)
        
        # Retrieve the full metadata for the k most similar chunks
        # I[0] contains the indices, we map them to metadata
        retrieved_chunks = [metadata[i] for i in I[0]]

        
        # ====================================================================
        # STEP 4: Filter chunks by temporal validity
        # ====================================================================
        
        # If a temporal anchor was detected, filter to only valid chunks
        if target_date:
            valid_chunks = filter_by_time(retrieved_chunks, target_date)
        else:
            # If no temporal context, use all retrieved chunks
            valid_chunks = retrieved_chunks

        
        # ====================================================================
        # STEP 5: Handle case with no valid results
        # ====================================================================
        
        # If temporal filter excluded all results, inform user
        if not valid_chunks:
            print("⚠️ No valid results found. Try rephrasing.")
            continue  # Go back to prompt for new query

        
        # ====================================================================
        # STEP 6: Generate GPT-4 answer from valid chunks
        # ====================================================================
        
        # Call GPT-4 with the top 5 valid chunks
        # GPT-4 will synthesize these into a coherent answer
        print("\n📄 Top Retrieved Chunks (after filtering):")
        for i, chunk in enumerate(valid_chunks[:5]):
            print(f"\n[{i+1}] {chunk['text'][:100]}...")  # show first 100 chars
            print(f"    Effective From: {chunk.get('effective_date')}")
            print(f"    Superseded On: {chunk.get('superseded_on')}")

        answer, sources = answer_with_gpt(query, valid_chunks[:5])
        
        # Display the generated answer
        print("\n🧠 GPT-4 Answer:\n")
        print(answer)
        
        # Optional: You could display sources here
        # For example: print(f"\nSources used: {list(sources.keys())}")


# ============================================================================
# SCRIPT ENTRY POINT - Run main function when executed directly
# ============================================================================

if __name__ == "__main__":
    main()
