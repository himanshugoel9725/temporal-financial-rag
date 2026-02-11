# src/chunk_documents.py
"""
This module is responsible for processing PDF documents by extracting their text content,
breaking the text into manageable chunks, and saving these chunks to text files.

The main purpose is to convert large PDF documents into smaller, overlapping text chunks
that can be used for machine learning, document analysis, or semantic searching tasks.
This preprocessing step helps prepare raw PDF data for downstream processing.
"""

import os
import pdfplumber  # Library for extracting text from PDF files
import nltk  # Natural Language Toolkit for text processing and tokenization
from pathlib import Path  # Cross-platform path handling
from tqdm import tqdm  # Progress bar library for visualizing iteration progress

# Download the 'punkt' tokenizer model from NLTK
# This is a pre-trained model that can intelligently split text into sentences
nltk.download("punkt")

# ============================================================================
# CONFIGURATION SETTINGS
# ============================================================================

# Path where input PDF files are stored
RAW_DIR = Path("data")

# Path where output text files with chunks will be saved
CHUNK_OUTPUT_DIR = Path("output/chunks")

# Create the output directory if it doesn't exist, also create parent directories if needed
CHUNK_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Maximum size of each chunk in characters
# A chunk of 500 characters is roughly 80-100 words, suitable for many ML applications
CHUNK_SIZE = 500  # characters

# Number of characters that should overlap between consecutive chunks
# This helps maintain context continuity between chunks when processing sequentially
# For example, if chunk 1 ends at character 500, chunk 2 might start at 400
CHUNK_OVERLAP = 100

# ============================================================================
# FUNCTION: extract_text_from_pdf
# ============================================================================
def extract_text_from_pdf(pdf_path):
    """
    Extracts all text content from a PDF file.
    
    This function opens a PDF file using pdfplumber, iterates through each page,
    extracts the text content, and combines all pages into a single text string.
    
    Args:
        pdf_path (str or Path): The file path to the PDF document to extract text from
    
    Returns:
        str: A single string containing all text from the entire PDF, with lines
             separated by newline characters. Returns empty string if PDF is empty.
    
    Process:
        1. Opens the PDF file using pdfplumber
        2. Iterates through each page in the PDF
        3. Extracts text from each page (returns empty string "" if page has no text)
        4. Joins all extracted text with newline characters as separators
    """
    with pdfplumber.open(pdf_path) as pdf:
        # Iterate through all pages, extract text from each, default to "" if empty
        # Then join all pages with newline character as separator
        return "\n".join(page.extract_text() or "" for page in pdf.pages)

# ============================================================================
# FUNCTION: chunk_text
# ============================================================================
def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Splits a large text into smaller chunks with optional sentence-level overlap.
    
    This function intelligently breaks text into chunks of approximately chunk_size
    characters while respecting sentence boundaries (doesn't split mid-sentence).
    It also adds overlap between chunks to maintain context continuity.
    
    Args:
        text (str): The input text to be chunked
        chunk_size (int): Target maximum size of each chunk in characters (default: 500)
        overlap (int): Number of characters of overlap to add between chunks (default: 100)
    
    Returns:
        list: A list of text chunks, each containing overlapping content
    
    Process - PART 1: Initial Sentence-Based Chunking
    -------
        1. Tokenizes the input text into individual sentences using NLTK
        2. Greedily accumulates sentences into chunks without exceeding chunk_size
        3. If adding another sentence would exceed chunk_size, the current chunk is finalized
           and a new chunk starts with that sentence
        
    Process - PART 2: Adding Overlap
    -------
        1. Creates overlapping chunks by combining adjacent chunks
        2. For each chunk at index i, concatenates the previous chunk (i-1) with current chunk (i)
        3. This creates context continuity between chunks for downstream processing
    
    Example:
        If chunks = ["Hello there", "how are you", "I am fine"]
        With overlap, they become:
        - ["Hello there how are you"]  (chunks 0-1 combined)
        - ["how are you I am fine"]     (chunks 1-2 combined)
    """
    
    # PART 1: Tokenize text into sentences
    # The 'sent_tokenize' function from NLTK intelligently splits text at sentence boundaries
    # It understands punctuation like periods, exclamation marks, question marks, etc.
    sentences = nltk.tokenize.sent_tokenize(text)
    
    # Initialize empty list to store chunks and empty string for current accumulation
    chunks, current = [], ""

    # PART 1: Iterate through sentences and group them into chunks
    for sent in sentences:
        # Check if adding this sentence would keep us under the chunk_size limit
        # len(current) bytes + 1 space + len(sent) bytes <= chunk_size
        if len(current) + len(sent) <= chunk_size:
            # Add sentence to current chunk with a leading space
            current += " " + sent
        else:
            # Current chunk is full; save it and start a new chunk with this sentence
            chunks.append(current.strip())  # Remove leading space before saving
            current = sent

    # Don't forget the last chunk that hasn't been saved yet
    if current:
        chunks.append(current.strip())

    # PART 2: Create overlapping chunks
    # Instead of using simple chunks, we create overlapped versions for better context
    overlapped = []
    
    # Iterate through each chunk position
    for i in range(0, len(chunks)):
        # Calculate the starting index for overlap
        # If i=0, start=0 (no previous chunk to overlap with)
        # If i>0, start=i-1 (include previous chunk for overlap)
        start = max(0, i - 1)
        
        # Combine chunks from 'start' to 'i+1' (current chunk inclusive)
        # For example:
        #   - At i=0: joins chunks[0:1] = just chunk 0
        #   - At i=1: joins chunks[0:2] = chunk 0 + chunk 1 (with overlap)
        #   - At i=2: joins chunks[1:3] = chunk 1 + chunk 2 (with overlap)
        joined = " ".join(chunks[start:i + 1])
        overlapped.append(joined)

    return overlapped

# ============================================================================
# FUNCTION: process_all_pdfs
# ============================================================================
def process_all_pdfs():
    """
    Main orchestration function that processes all PDF files in the raw data directory.
    
    This function:
    1. Finds all PDF files in the RAW_DIR directory
    2. For each PDF, extracts the text content
    3. Chunks the extracted text into smaller pieces
    4. Saves all chunks to a text file in the output directory
    
    The output file structure:
    - Location: output/chunks/{original_filename}.txt
    - Format: Each chunk is labeled with [CHUNK {index}] followed by the chunk content
    
    Progress Tracking:
    - Uses tqdm progress bar to show real-time progress of PDF processing
    - Useful for understanding how many PDFs have been processed
    """
    
    # Iterate through all PDF files in the data directory with a progress bar
    # RAW_DIR.glob("*.pdf") finds all files ending in .pdf in the RAW_DIR
    for file in tqdm(RAW_DIR.glob("*.pdf")):
        
        # Extract all text content from the current PDF file
        text = extract_text_from_pdf(file)
        
        # Break the extracted text into overlapping chunks
        chunks = chunk_text(text)
        
        # Save the chunks to an output text file
        # Convert PDF filename (e.g., "document.pdf") to output filename (e.g., "document.txt")
        output_file_path = CHUNK_OUTPUT_DIR / f"{file.stem}.txt"
        
        with open(output_file_path, "w") as f:
            # Iterate through all chunks and write them to the file
            for i, chunk in enumerate(chunks):
                # Write a chunk header with its index number
                f.write(f"[CHUNK {i}]\n")
                # Write the actual chunk content
                f.write(f"{chunk}\n")
                # Add extra newline for readability between chunks
                f.write("\n")

# ============================================================================
# MAIN EXECUTION
# ============================================================================
if __name__ == "__main__":
    """
    Entry point for the script.
    
    The 'if __name__ == "__main__"' condition ensures this code only runs when
    the script is executed directly, not when it's imported as a module in another file.
    
    This calls the main function that processes all PDFs in the data directory.
    """
    process_all_pdfs()
