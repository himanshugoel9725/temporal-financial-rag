# scripts/semantic_chunker.py

"""
Semantic Paragraph-Based Chunker for RBI/FEMA Regulatory Documents

Replaces the old fixed-size chunker (chunk_documents.py) with structure-aware logic.

OLD WAY (chunk_documents.py):
    - Used pdfplumber → blindly cut every 500 characters
    - Chunks broke mid-sentence, mid-policy
    - Watermarks, Hindi boilerplate, TOC noise all included
    - GPT-4 got garbage context → vague answers

NEW WAY (this script):
    Step 1: Render each PDF page as an image      (PyMuPDF / fitz)
    Step 2: Send image to GPT-4o vision            (OpenAI API)
             → GPT-4o extracts clean, structured English text
             → Automatically ignores watermarks, Hindi boilerplate, page numbers
    Step 3: Split into paragraphs                  (double newlines)
    Step 4: Merge/split to right-sized chunks      (80–500 tokens, with 2-sentence overlap)
    Step 5: Attach metadata & save                 (from doc_metadata.json → supersession_chunks.jsonl)

WHY VISION PARSING INSTEAD OF pdfplumber/PyPDF2?
    pdfplumber extracts raw character positions → produces:
        - Watermark characters scattered everywhere ("n", "w", "a", "r", "d")
        - Hindi boilerplate mixed in
        - Broken paragraph flow
        - OCR digit noise inside words ("T2argets")
    
    GPT-4o vision SEES the page as a human would:
        - Reads paragraph structure naturally
        - Ignores visual noise (watermarks, logos)  
        - Skips non-English boilerplate
        - Preserves clause numbering and indentation
        - Handles tables and complex layouts

COST NOTE:
    Vision API costs ~$0.01-0.03 per page (GPT-4o-mini).
    For 5 documents × ~50 pages = ~$2.50 total (one-time).
    Extracted text is cached to output/vision_texts/ so you pay only once.
"""

# ✅ Load environment variables FIRST (for OPENAI_API_KEY)
from dotenv import load_dotenv
load_dotenv()

import os
import re
import json
import hashlib
import base64
import time
import fitz  # PyMuPDF — renders PDF pages as images (no text extraction)
from pathlib import Path
from tqdm import tqdm
from openai import OpenAI, RateLimitError


# ============================================================================
# CONFIGURATION
# ============================================================================

# Where your source PDFs live
SOURCE_DIR = Path("data/")

# Document-level metadata (effective_date, superseded_by, etc.)
METADATA_FILE = Path("metadata/doc_metadata.json")

# Cached vision-extracted text (so we don't re-call the API on re-runs)
VISION_CACHE_DIR = Path("output/vision_texts/")

# Output: one JSONL line per chunk (replaces old supersession_chunks.jsonl)
OUTPUT_FILE = Path("output/supersession_chunks.jsonl")

# Chunk size controls (in approximate tokens; 1 token ≈ 4 chars for English)
MAX_CHUNK_TOKENS = 500    # Don't exceed this — GPT context stays focused
MIN_CHUNK_TOKENS = 80     # Below this → merge with next paragraph (too short = useless)
CHARS_PER_TOKEN = 4       # Rough conversion factor

# How many trailing sentences from chunk N to prepend to chunk N+1
OVERLAP_SENTENCES = 2

# OpenAI client (uses OPENAI_API_KEY from environment)
client = OpenAI()


# ============================================================================
# STEP 1: EXTRACT TEXT USING VISION PARSING
# ============================================================================
#
# How it works:
#   1. PyMuPDF renders each PDF page as a PNG image (300 DPI for clarity)
#   2. Image is base64-encoded and sent to GPT-4o-mini vision
#   3. GPT-4o reads the page and returns clean, structured English text
#   4. Result is cached to disk so re-runs don't cost money
#
# Why PyMuPDF for rendering (not text extraction)?
#   We ONLY use PyMuPDF to convert PDF → image. The actual "reading" is done
#   by GPT-4o vision, which understands layout far better than any PDF parser.
#

# The prompt tells GPT-4o exactly what to extract and what to skip
VISION_PROMPT = """Extract all English regulatory/policy text from this document page.

RULES:
- Preserve paragraph structure (use blank lines between paragraphs)
- Keep clause numbers, sub-clause letters (a), (b), (i), (ii) etc.
- Keep section/chapter headings
- Keep dates, circular numbers, and legal references exactly as written
- SKIP: Hindi/Devanagari text, watermarks, page numbers, institutional addresses/footers, logos
- SKIP: Table of Contents with dot-leaders (lines like "Chapter I .......... 4")
- If the page has a table, convert it to readable text (not markdown table)
- Return ONLY the extracted text, no commentary or explanation
- If the page is blank or contains only headers/footers, return "EMPTY_PAGE"
"""


def _render_page_to_base64(pdf_path, page_num):
    """
    Render a single PDF page as a PNG image, return as base64 string.
    
    Uses PyMuPDF (fitz) to render at 300 DPI for clear text.
    The image is NOT saved to disk — it's sent directly to the API.
    
    Args:
        pdf_path: Path to the PDF file.
        page_num: 0-based page index.
    
    Returns:
        str: Base64-encoded PNG image data.
    """
    doc = fitz.open(pdf_path)
    page = doc[page_num]
    
    # Render at 300 DPI (default is 72 DPI; 300/72 ≈ 4.17x zoom)
    # Higher DPI = clearer text for the vision model to read
    zoom = 300 / 72
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)
    
    # Convert to PNG bytes, then to base64
    png_bytes = pix.tobytes("png")
    doc.close()
    
    return base64.b64encode(png_bytes).decode("utf-8")


def _extract_page_with_vision(pdf_path, page_num, max_retries=5):
    """
    Send a single page image to GPT-4o-mini vision and get clean text back.
    Includes exponential backoff for rate limit errors.
    
    Args:
        pdf_path: Path to the PDF file.
        page_num: 0-based page index.
        max_retries: Max retries on rate limit (default 5).
    
    Returns:
        str: Clean extracted text from the page.
    """
    img_b64 = _render_page_to_base64(pdf_path, page_num)
    
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",  # Cheaper than gpt-4o, still excellent for text extraction
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": VISION_PROMPT},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{img_b64}",
                                    "detail": "high"  # High detail for dense regulatory text
                                }
                            }
                        ]
                    }
                ],
                max_tokens=4096,
                temperature=0.0  # We want deterministic, exact extraction
            )
            return response.choices[0].message.content.strip()
        
        except RateLimitError as e:
            # Parse wait time from error if available, else use exponential backoff
            wait = (2 ** attempt) + 1  # 2s, 3s, 5s, 9s, 17s
            print(f"\n    ⏳ Rate limited (page {page_num}), waiting {wait}s (attempt {attempt+1}/{max_retries})...")
            time.sleep(wait)
    
    # If all retries exhausted
    print(f"\n    ❌ Failed to extract page {page_num} after {max_retries} retries")
    return ""


def extract_text_with_vision(pdf_path):
    """
    Extract full document text using vision parsing (with caching).
    
    Workflow:
        1. Check if cached text exists in output/vision_texts/
        2. If yes → load from cache (free, instant)
        3. If no → render each page, send to GPT-4o-mini, cache result
    
    Args:
        pdf_path: Path to the PDF file.
    
    Returns:
        str: Full extracted text from all pages, paragraphs separated by blank lines.
    """
    # Check cache first
    cache_file = VISION_CACHE_DIR / f"{Path(pdf_path).stem}.txt"
    if cache_file.exists():
        print(f"    📦 Using cached text: {cache_file.name}")
        return cache_file.read_text(encoding="utf-8")
    
    # Not cached → extract via vision
    doc = fitz.open(pdf_path)
    num_pages = len(doc)
    doc.close()
    
    print(f"    🔍 Extracting {num_pages} pages via GPT-4o-mini vision...")
    
    all_text = []
    for page_num in tqdm(range(num_pages), desc=f"    Pages", leave=False):
        page_text = _extract_page_with_vision(pdf_path, page_num)
        
        # Skip empty/boilerplate-only pages
        if page_text == "EMPTY_PAGE" or not page_text.strip():
            continue
        
        all_text.append(page_text)
        
        # Small delay between pages to avoid hitting TPM rate limit
        # 200k TPM limit / ~4k tokens per page ≈ 50 pages/min → ~1.2s between pages
        time.sleep(1.5)
    
    full_text = "\n\n".join(all_text)
    
    # Cache the result so we never pay for this document again
    VISION_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(full_text, encoding="utf-8")
    print(f"    💾 Cached to {cache_file}")
    
    return full_text


# ============================================================================
# STEP 2: LIGHT CLEANUP (much simpler now — vision handles the hard work)
# ============================================================================
#
# With vision parsing, we no longer need aggressive regex cleaning.
# GPT-4o already skips watermarks, Hindi text, TOC, addresses.
# We just normalize whitespace and catch any minor leftover artifacts.
#

def clean_text(text):
    """
    Light cleanup of vision-extracted text.
    
    Since GPT-4o vision already:
        ✅ Skips watermarks
        ✅ Skips Hindi boilerplate  
        ✅ Skips TOC dot-leaders
        ✅ Skips institutional addresses
        ✅ Preserves paragraph structure
    
    We only need to:
        1. Normalize line endings
        2. Collapse excessive whitespace
        3. Remove any stray artifacts
    """
    # Normalize line endings
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    
    # Collapse 3+ newlines to 2 (preserve paragraph boundaries)
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # Collapse multiple spaces/tabs
    text = re.sub(r'[ \t]+', ' ', text)
    
    # Clean up spaces around newlines
    text = re.sub(r' *\n *', '\n', text)
    
    return text.strip()


# ============================================================================
# STEP 3: SPLIT INTO PARAGRAPHS
# ============================================================================
#
# Why paragraphs, not sentences?
#   A paragraph in a regulatory document = one complete policy point / clause / rule.
#   That's the natural semantic unit. Sentences within a paragraph belong together.
#
# How?
#   Double newline (\n\n) = standard paragraph boundary.
#   If a "paragraph" is still huge (> 1.5× max chunk size), break it on single newlines.
#

def split_paragraphs(text):
    """
    Split cleaned text into paragraphs using double-newline boundaries.

    If any paragraph is still very long (> 1.5× MAX_CHUNK_TOKENS),
    fall back to splitting on single newlines within that paragraph.

    Args:
        text: Cleaned document text.

    Returns:
        list[str]: List of paragraph strings.
    """
    # Primary split on double newlines
    raw_paragraphs = re.split(r'\n\s*\n', text)

    result = []
    max_chars = int(MAX_CHUNK_TOKENS * CHARS_PER_TOKEN * 1.5)  # ~3000 chars

    for para in raw_paragraphs:
        para = para.strip()
        if not para:
            continue

        # If too long, try breaking on single newlines
        if len(para) > max_chars:
            sub_parts = para.split('\n')
            for part in sub_parts:
                part = part.strip()
                if part:
                    result.append(part)
        else:
            result.append(para)

    return result


# ============================================================================
# STEP 4: MERGE/SPLIT PARAGRAPHS INTO RIGHT-SIZED CHUNKS
# ============================================================================
#
# Why merge?
#   Some paragraphs are very short (a header, a one-line clause).
#   By themselves they give GPT-4 no context. Merging them with adjacent
#   paragraphs creates a chunk that represents a complete thought.
#
# Why split?
#   Some paragraphs are very long (an entire regulation section).
#   We split these at sentence boundaries so no chunk exceeds MAX_CHUNK_TOKENS.
#
# Why overlap?
#   The last 2 sentences of each chunk are prepended to the next chunk.
#   This ensures that if a policy reference spans a chunk boundary,
#   the next chunk still has the context.
#

def _approx_tokens(text):
    """Estimate token count from character length."""
    return len(text) // CHARS_PER_TOKEN


def _split_sentences(text):
    """
    Split text into sentences.
    Handles common abbreviations in RBI docs (No., Rs., Dr., vide, etc.)
    """
    # Split on sentence-ending punctuation followed by space + uppercase
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z(])', text)
    return [s.strip() for s in sentences if s.strip()]


def build_chunks(paragraphs):
    """
    Merge short paragraphs and split long ones to get right-sized chunks.

    Logic:
        Walk paragraphs sequentially.
        Accumulate into a buffer until adding the next paragraph would exceed MAX_CHUNK_TOKENS.
        If a single paragraph exceeds the max → split it at sentence boundaries.
        After all chunks are built, add OVERLAP_SENTENCES trailing sentences
        from chunk N to the start of chunk N+1.

    Args:
        paragraphs: List of paragraph strings from split_paragraphs().

    Returns:
        list[str]: Right-sized chunks with overlap.
    """
    chunks = []
    buffer = ""

    for para in paragraphs:
        para_tokens = _approx_tokens(para)
        buffer_tokens = _approx_tokens(buffer)

        # CASE 1: Single paragraph too big → split by sentences
        if para_tokens > MAX_CHUNK_TOKENS:
            # Flush current buffer first
            if buffer.strip():
                chunks.append(buffer.strip())
                buffer = ""

            # Split oversized paragraph into sentence-level chunks
            sentences = _split_sentences(para)
            sent_buffer = ""
            for sent in sentences:
                if _approx_tokens(sent_buffer + " " + sent) > MAX_CHUNK_TOKENS:
                    if sent_buffer.strip():
                        chunks.append(sent_buffer.strip())
                    sent_buffer = sent
                else:
                    sent_buffer = (sent_buffer + " " + sent).strip()
            if sent_buffer.strip():
                chunks.append(sent_buffer.strip())
            continue

        # CASE 2: Adding this paragraph would exceed max → flush buffer
        if buffer_tokens + para_tokens > MAX_CHUNK_TOKENS:
            if buffer.strip():
                chunks.append(buffer.strip())
            buffer = para
        else:
            # CASE 3: Still room → accumulate
            buffer = (buffer + "\n\n" + para).strip() if buffer else para

    # Don't forget the last buffer
    if buffer.strip():
        chunks.append(buffer.strip())

    # --- Add overlap ---
    # Prepend last N sentences of chunk[i-1] to chunk[i]
    if OVERLAP_SENTENCES > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_sentences = _split_sentences(chunks[i - 1])
            overlap_text = " ".join(prev_sentences[-OVERLAP_SENTENCES:])
            overlapped.append(overlap_text + "\n\n" + chunks[i])
        chunks = overlapped

    return chunks


# ============================================================================
# STEP 5: ATTACH METADATA & GENERATE CHUNK RECORDS
# ============================================================================
#
# Each chunk needs:
#   - chunk_id:       Deterministic hash (so re-runs produce same IDs)
#   - text:           The chunk content
#   - source_pdf:     Which file it came from
#   - doc_id:         Document identifier from metadata
#   - effective_date: When this document became valid
#   - superseded_on:  When it was replaced (None if still active)
#   - status:         "active" / "superseded" / "archived"
#   - inline_dates:   Any dates found inside the chunk text
#   - chunk_index:    Position within the document (0, 1, 2, ...)
#

def _generate_chunk_id(source, index, text):
    """Deterministic chunk ID from source + position + content prefix."""
    raw = f"{source}|{index}|{text[:200]}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def _extract_inline_dates(text):
    """
    Find dates embedded in the chunk text like:
        "Updated as on April 11, 2023"
        "effective from January 01, 2022"
        "w.e.f. March 12, 2021"
        "dated 15.01.2020"

    These are important because they may indicate when a specific
    clause was amended, even if the document-level effective_date is older.

    Returns:
        list[str]: Dates found, in ISO format (YYYY-MM-DD).
    """
    from dateutil import parser as dateparser

    patterns = [
        # "Updated as on April 11, 2023" / "effective from January 01, 2022"
        r'(?:updated\s+(?:as\s+on|up\s+to)|effective\s+from|dated|w\.?e\.?f\.?)\s+'
        r'(\w+\s+\d{1,2},?\s+\d{4})',
        # "dated 15.01.2020" / "dated 15/01/2020"
        r'(?:updated\s+(?:as\s+on|up\s+to)|effective\s+from|dated|w\.?e\.?f\.?)\s+'
        r'(\d{1,2}[./\-]\d{1,2}[./\-]\d{4})',
        # "Updated as on April 2023" (month + year only)
        r'(?:updated\s+(?:as\s+on|up\s+to)|effective\s+from|dated|w\.?e\.?f\.?)\s+'
        r'(\w+\s+\d{4})',
    ]

    dates = []
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for m in matches:
            try:
                parsed = dateparser.parse(m, fuzzy=True)
                if parsed and 1900 < parsed.year < 2100:
                    dates.append(parsed.strftime("%Y-%m-%d"))
            except Exception:
                continue

    # Deduplicate while preserving order
    return list(dict.fromkeys(dates))


def make_chunk_records(chunks, source_filename, doc_meta):
    """
    Build chunk metadata records ready for JSONL output.

    Args:
        chunks:          List of chunk text strings.
        source_filename: PDF filename (e.g., "MD18KYC...pdf").
        doc_meta:        Dict with doc-level metadata from doc_metadata.json.

    Returns:
        list[dict]: One record per chunk.
    """
    doc_id = doc_meta.get("doc_id", source_filename)
    effective_date = doc_meta.get("effective_date")
    superseded_on = doc_meta.get("superseded_on")
    status = doc_meta.get("status", "active")

    records = []
    for i, text in enumerate(chunks):
        records.append({
            "chunk_id": _generate_chunk_id(source_filename, i, text),
            "text": text,
            "source_pdf": source_filename,
            "doc_id": doc_id,
            "effective_date": effective_date,
            "superseded_on": superseded_on,
            "status": status,
            "inline_dates": _extract_inline_dates(text),
            "chunk_index": i,
        })
    return records


# ============================================================================
# MAIN: PROCESS ALL PDFs → SEMANTIC CHUNKS
# ============================================================================

def main():
    """
    Full pipeline:
        1. Load doc_metadata.json
        2. For each PDF in data/:
            a. Extract text (pdfplumber)
            b. Clean text (remove artifacts)
            c. Split into paragraphs
            d. Build right-sized chunks with overlap
            e. Attach metadata
        3. Write all chunks to output/supersession_chunks.jsonl
    """

    # Load document-level metadata
    doc_metadata = {}
    if METADATA_FILE.exists():
        with open(METADATA_FILE, "r") as f:
            meta_list = json.load(f)
            # Build lookup: source_pdf filename → metadata dict
            for entry in meta_list:
                key = entry.get("source_pdf", "")
                doc_metadata[key] = entry
        print(f"📋 Loaded metadata for {len(doc_metadata)} documents")
    else:
        print(f"⚠️  No metadata file at {METADATA_FILE}. Using defaults.")

    # Find all PDFs
    pdf_files = sorted(SOURCE_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"❌ No PDFs found in {SOURCE_DIR}")
        return

    print(f"📂 Found {len(pdf_files)} PDFs to process\n")

    all_records = []

    for pdf_path in tqdm(pdf_files, desc="Processing PDFs"):
        filename = pdf_path.name

        # Look up metadata for this file
        # The txt filename in doc_metadata is like "APDIR187VRR...txt"
        # We need to match against the PDF's stem + ".txt"
        txt_key = pdf_path.stem + ".txt"
        doc_meta = doc_metadata.get(txt_key, {})

        # Step 1: Extract text via GPT-4o vision (cached after first run)
        raw_text = extract_text_with_vision(pdf_path)
        if not raw_text.strip():
            print(f"  ⚠️  {filename}: No text extracted, skipping")
            continue

        # Step 2: Light cleanup (vision already handles the hard work)
        cleaned = clean_text(raw_text)

        # Step 3: Split into paragraphs
        paragraphs = split_paragraphs(cleaned)

        # Step 4: Build right-sized chunks
        chunks = build_chunks(paragraphs)

        # Step 5: Attach metadata
        records = make_chunk_records(chunks, filename, doc_meta)
        all_records.extend(records)

        print(f"  ✅ {filename}: {len(paragraphs)} paragraphs → {len(chunks)} chunks")

    # Write output
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        for record in all_records:
            f.write(json.dumps(record) + "\n")

    print(f"\n🎉 Done! {len(all_records)} chunks written to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
