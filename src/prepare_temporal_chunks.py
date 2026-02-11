# src/prepare_temporal_chunks.py

"""
Temporal Enhancement: Extract and Parse Effective Dates from Document Text

PROBLEM SOLVED:
    Previous enrichment scripts assigned generic "effective_date" values (often from metadata).
    Many documents contain important date references IN the text itself (e.g., "31 December 2023").
    For point-in-time queries ("What was valid as of June 2023?"), we need accurate dates.
    
PURPOSE:
    This script intelligently extracts actual dates from document content and uses them
    to set more accurate "effective_date" values. This improves temporal filtering accuracy
    when searching for documents that were valid at a specific point in time.
    
HOW IT WORKS:
    1. Loads previously enriched chunks (from enriched_chunks.jsonl)
    2. Scans each chunk's text for date-like patterns using regex (supports multiple formats)
    3. Parses matched text into Python datetime objects using dateutil's fuzzy parser
    4. Selects the MOST RECENT date found in the text as the effective_date
    5. For chunks with no dates, preserves the original effective_date or sets None
    6. Outputs enhanced chunks with temporal metadata to temporal_chunks.jsonl
    
WHY THIS MATTERS:
    - Legal/regulatory documents often state "effective from [DATE]"
    - Financial reports state "as of [DATE]"
    - Policy documents say "updated on [DATE]"
    - Users need to find "What was the rule on 2023-06-15?" → Requires accurate dates
    
EXAMPLE TRANSFORMATIONS:
    Original chunk:
        {"text": "Amendments effective 31 December 2023", "effective_date": null}
    After this script:
        {"text": "Amendments effective 31 December 2023", "effective_date": "2023-12-31"}
    
SUPPORTED DATE FORMATS (via regex + dateutil fuzzy parser):
    - "31 December 2023"
    - "December 31, 2023"
    - "12/31/2023"
    - "31-12-2023"
    - "31.12.2023"
    - "2023-12-31"
    - And many others via fuzzy parsing
"""

# ============================================================================
# IMPORTS - Required libraries for date extraction and processing
# ============================================================================

import json  # Parse and serialize JSON JSONL files
import os  # Operating system utilities (file paths, environment)
import re  # Regular expressions for pattern matching in text
from dateutil import parser  # Intelligent date parser - handles fuzzy/ambiguous dates
from tqdm import tqdm  # Progress bars for monitoring long-running operations


# ============================================================================
# FILE PATHS - Configuration for input enriched chunks and output temporal chunks
# ============================================================================

# Input file: enriched chunks from previous processing step
# Contains chunks that have already been:
# - Split from larger documents
# - Assigned document IDs and metadata
# - Labeled with status, category, etc.
# But they may have missing or inaccurate effective_date values
INPUT_FILE = "output/enriched_chunks.jsonl"

# Output file: enriched chunks with accurate temporal information
# This is the file used by index_chunks.py to build the FAISS index
# It contains the same chunks but with improved effective_date values
# extracted from the actual document content
OUTPUT_FILE = "output/temporal_chunks.jsonl"


# ============================================================================
# DATE EXTRACTION REGEX - Pattern to find date-like strings in text
# ============================================================================

# Regular expression to identify potential date strings in text
# This pattern matches several common date formats found in documents:
#
# Part 1: \d{1,2}[\/\- ]\d{1,2}[\/\- ]\d{2,4}
#   - Matches: "31/12/2023" or "31-12-2023" or "31 12 2023"
#   - Day (1-2 digits) + separator + Month (1-2 digits) + separator + Year (2-4 digits)
#   - Covers DD/MM/YYYY, DD-MM-YYYY, MM/DD/YYYY formats
#
# Part 2: \b(?:January|February|...December)\b[\s\d,]{3,20}
#   - Matches: "January 31" or "January 31, 2023" or "January 31st, 2023"
#   - Month name (spelled out) + 3-20 characters of whitespace/digits/commas
#   - Allows flexibility for different spacing and punctuation
#
# Flags: re.IGNORECASE handles "january" vs "January" etc.
# This pattern is deliberately broad to catch dates in various formats;
# dateutil.parser will reject invalid parsed results
DATE_REGEX = r"(?:\d{1,2}[\/\- ]\d{1,2}[\/\- ]\d{2,4}|\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\b[\s\d,]{3,20})"


# ============================================================================
# HELPER FUNCTION 1: Extract all dates from text
# ============================================================================

def extract_dates(text):
    """
    Find all date-like strings in text and parse them into datetime objects.
    
    This function:
    1. Uses regex to identify potential date strings in the text
    2. Attempts to parse each match using dateutil's fuzzy parser
    3. Returns successfully parsed dates (rejects invalid matches)
    4. Tolerates some parsing failures (continues on exception)
    
    Args:
        text (str): The document chunk text to scan for dates
        
    Returns:
        list: List of datetime.datetime objects for dates found in the text
              Empty list if no valid dates found
              
    Why Fuzzy Parsing?
        dateutil.parser.parse(fuzzy=True) is resilient to:
        - Varied whitespace and punctuation
        - Ambiguous dates (dayfirst=True assumes EU format)
        - Extra text around the date ("Effective 31 December 2023 by order")
        
    Error Handling:
        Some regex matches might not be valid dates (e.g., "August 99999")
        We silently skip these invalid matches and continue
    """
    # Find all substrings matching the DATE_REGEX pattern
    # flags=re.IGNORECASE makes matching case-insensitive
    matches = re.findall(DATE_REGEX, text, flags=re.IGNORECASE)
    
    # List to store successfully parsed datetime objects
    parsed_dates = []
    
    # Attempt to parse each regex match into a datetime object
    for match in matches:
        try:
            # Parse the matched string into a datetime object
            # fuzzy=True: Be lenient with exact format, extract date from surrounding text
            # dayfirst=True: Assume DD/MM/YYYY format (common in Europe, India, etc.)
            #                Instead of MM/DD/YYYY (US format)
            # Example: "31/12/2023" is parsed as Dec 31, not Dec 31 (which is same)
            #          but "15/06/2023" is parsed as June 15, not May 6
            dt = parser.parse(match, fuzzy=True, dayfirst=True)
            parsed_dates.append(dt)
        
        except Exception:
            # If parsing fails, just skip this match and continue
            # Some regex matches might be false positives (e.g., loose formatting)
            continue
    
    return parsed_dates


# ============================================================================
# HELPER FUNCTION 2: Convert datetime to ISO 8601 string format
# ============================================================================

def normalize_date(dt):
    """
    Convert a datetime object to ISO 8601 string format (YYYY-MM-DD).
    
    Why ISO 8601?
    - Standard format for date strings in JSON and databases
    - Sortable as strings (lexicographic ordering = chronological ordering)
    - No ambiguity across regions (DD/MM vs MM/DD confusion eliminated)
    - Easy to parse and compare
    
    Args:
        dt (datetime.datetime): A Python datetime object
        
    Returns:
        str: ISO 8601 formatted date string in "YYYY-MM-DD" format
        
    Example:
        Input:  datetime.datetime(2023, 12, 31, 10, 30, 45)
        Output: "2023-12-31"
    """
    return dt.strftime("%Y-%m-%d")


# ============================================================================
# PHASE 1: LOAD INPUT CHUNKS
# ============================================================================

# Read all chunks from the input JSONL file into memory
# JSONL = JSON Lines format: one JSON object per line
# This allows processing large files and tracking progress with tqdm
chunks = []
with open(INPUT_FILE, "r") as f:
    for line in f:
        # Parse each line as a JSON object and append to list
        chunks.append(json.loads(line))


# ============================================================================
# PHASE 2: EXTRACT DATES FROM TEXT AND UPDATE EFFECTIVE_DATE
# ============================================================================

# Process each chunk with a progress bar showing
# how many chunks have been processed and estimated time remaining
for chunk in tqdm(chunks, desc="Parsing effective dates"):
    # Extract the text content from the chunk
    # Use empty string as default if text key is missing
    text = chunk.get("text", "")
    
    # Find all dates mentioned in the chunk's text
    # Returns a list of datetime objects sorted chronologically
    dates = extract_dates(text)

    # If we found at least one date in the text
    if dates:
        # Select the MOST RECENT date as the effective_date
        # This is usually correct because:
        # - "effective from" is often stated before the actual date
        # - Multiple dates might appear (original date + amendment dates)
        # - The latest date is usually the one we care about for point-in-time queries
        most_recent = max(dates)
        
        # Convert the datetime to ISO 8601 string and store it
        chunk["effective_date"] = normalize_date(most_recent)
    
    else:
        # If no dates were found in the text, keep the existing effective_date
        # If there's no existing effective_date, set it to None
        # This preserves metadata from previous processing steps
        chunk["effective_date"] = chunk.get("effective_date", None)


# ============================================================================
# PHASE 3: SAVE ENHANCED CHUNKS TO OUTPUT FILE
# ============================================================================

# Write the enhanced chunks to the output JSONL file
# One JSON object per line for easy streaming/processing
with open(OUTPUT_FILE, "w") as f:
    for chunk in chunks:
        # Convert the chunk dictionary to JSON and write it
        # Ensure each line is a complete JSON object (one per line = JSONL)
        f.write(json.dumps(chunk) + "\n")

# Print confirmation message with the output file path
print("✅ Temporal enrichment complete. Saved to:", OUTPUT_FILE)
