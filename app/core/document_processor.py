"""
Layer 1: Document Processing
- Accepts PDFs (clean or scanned), images, text files
- Extracts text via pdfplumber (digital) or pytesseract (scanned/image)
- Produces structured metadata + clean text
- Chunks text into overlapping windows for retrieval
"""

import json
import re
import unicodedata
from pathlib import Path
from typing import Optional
import pdfplumber
import pytesseract
from PIL import Image, ImageFilter, ImageEnhance
from app.config import config


# ─────────────────────────────────────────────
# Chunker
# ─────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> list[dict]:
    """
    Split text into overlapping word-based chunks.
    Returns list of {chunk_id, text, start_word, end_word}.
    """
    chunk_size = chunk_size or config.CHUNK_SIZE
    overlap = overlap or config.CHUNK_OVERLAP

    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    chunk_id = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunks.append({
            "chunk_id": chunk_id,
            "text": " ".join(chunk_words),
            "start_word": start,
            "end_word": end,
        })
        chunk_id += 1
        if end == len(words):
            break
        start += chunk_size - overlap

    return chunks


# ─────────────────────────────────────────────
# Text cleaning
# ─────────────────────────────────────────────

def clean_text(raw: str) -> str:
    """Normalize unicode, collapse whitespace, remove control chars."""
    # Normalize unicode (handles ligatures, accents etc.)
    text = unicodedata.normalize("NFKC", raw)
    # Remove control characters except newlines/tabs
    text = "".join(c for c in text if unicodedata.category(c) != "Cc" or c in "\n\t")
    # Collapse multiple blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse horizontal whitespace
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


# ─────────────────────────────────────────────
# Image pre-processing for OCR
# ─────────────────────────────────────────────

def preprocess_image_for_ocr(image: Image.Image) -> Image.Image:
    """
    Sharpen, enhance contrast, convert to grayscale.
    Improves tesseract accuracy on noisy/low-res scans.
    """
    image = image.convert("L")                          # grayscale
    image = image.filter(ImageFilter.SHARPEN)           # sharpen edges
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(2.0)                       # boost contrast
    return image


# ─────────────────────────────────────────────
# Per-page extraction (digital PDF)
# ─────────────────────────────────────────────

def extract_page_digital(page) -> str:
    """Extract text from a digital PDF page via pdfplumber."""
    text = page.extract_text()
    return text if text else ""


def extract_page_ocr(page) -> str:
    """
    Rasterise a pdfplumber page to an image and run tesseract OCR.
    Used when digital extraction yields nothing (scanned page).
    """
    img = page.to_image(resolution=300).original
    img = preprocess_image_for_ocr(img)
    return pytesseract.image_to_string(img, config="--psm 6")


# ─────────────────────────────────────────────
# Metadata extraction
# ─────────────────────────────────────────────

def extract_metadata(text: str, filename: str, num_pages: int) -> dict:
    """
    Pull structured fields from extracted text using simple heuristics.
    Returns dict of metadata fields useful for downstream drafting.
    """
    metadata = {
        "filename": filename,
        "num_pages": num_pages,
        "parties": [],
        "dates": [],
        "case_numbers": [],
        "document_type": infer_document_type(text),
    }

    # Dates: various formats
    date_patterns = [
        r"\b(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4})\b",
        r"\b(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|"
        r"September|October|November|December)\s+\d{4})\b",
        r"\b((?:January|February|March|April|May|June|July|August|"
        r"September|October|November|December)\s+\d{1,2},?\s+\d{4})\b",
    ]
    dates = set()
    for pat in date_patterns:
        dates.update(re.findall(pat, text, re.IGNORECASE))
    metadata["dates"] = sorted(dates)

    # Case numbers
    case_patterns = [
        r"\bCase\s+No\.?\s*([\w\-\/]+)\b",
        r"\bCause\s+No\.?\s*([\w\-\/]+)\b",
        r"\b([\w]{2,5}-\d{2,6}-\w*)\b",
    ]
    case_numbers = set()
    for pat in case_patterns:
        case_numbers.update(re.findall(pat, text, re.IGNORECASE))
    metadata["case_numbers"] = list(case_numbers)

    # Parties — naive heuristic: look for "v." / "vs." patterns
    party_match = re.search(
        r"([A-Z][A-Za-z\s\.,]+)\s+v(?:s)?\.?\s+([A-Z][A-Za-z\s\.,]+)",
        text
    )
    if party_match:
        metadata["parties"] = [
            party_match.group(1).strip(),
            party_match.group(2).strip(),
        ]

    return metadata


def infer_document_type(text: str) -> str:
    """Heuristic document type classification from keywords. Order matters — most specific first."""
    text_lower = text.lower()
    if any(k in text_lower for k in ["affidavit", "sworn", "deponent"]):
        return "affidavit"
    if any(k in text_lower for k in ["formal notice", "notice of termination", "cease and desist",
                                       "hereby notified", "take notice"]):
        return "notice"
    if any(k in text_lower for k in ["judgment", "order", "court hereby"]):
        return "court_order"
    if any(k in text_lower for k in ["memorandum", "memo", "internal"]):
        return "memo"
    if any(k in text_lower for k in ["contract", "master services agreement", "hereby agrees"]):
        return "contract"
    if "notice" in text_lower:
        return "notice"
    return "unknown"


# ─────────────────────────────────────────────
# Main processor
# ─────────────────────────────────────────────

def process_document(file_path: Path) -> dict:
    """
    Full Layer 1 pipeline for a single document.

    Returns:
        {
          doc_id, filename, num_pages, extraction_method,
          raw_text, clean_text, metadata, chunks
        }

    Raises ValueError for unsupported file types.
    """
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        return _process_pdf(file_path)
    elif suffix in {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}:
        return _process_image(file_path)
    elif suffix in {".txt", ".md"}:
        return _process_text(file_path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def _process_pdf(file_path: Path) -> dict:
    pages_text = []
    extraction_methods = []

    with pdfplumber.open(file_path) as pdf:
        num_pages = len(pdf.pages)
        for page in pdf.pages:
            digital_text = extract_page_digital(page)
            # If digital extraction gives us at least 50 chars, use it.
            # Otherwise fall back to OCR.
            if len(digital_text.strip()) >= 50:
                pages_text.append(digital_text)
                extraction_methods.append("digital")
            else:
                ocr_text = extract_page_ocr(page)
                pages_text.append(ocr_text)
                extraction_methods.append("ocr")

    raw_text = "\n\n".join(pages_text)
    cleaned = clean_text(raw_text)
    method = "mixed" if len(set(extraction_methods)) > 1 else extraction_methods[0] if extraction_methods else "none"

    metadata = extract_metadata(cleaned, file_path.name, num_pages)
    chunks = chunk_text(cleaned)

    return {
        "doc_id": file_path.stem,
        "filename": file_path.name,
        "file_path": str(file_path),
        "num_pages": num_pages,
        "extraction_method": method,
        "raw_text": raw_text,
        "clean_text": cleaned,
        "metadata": metadata,
        "chunks": chunks,
        "num_chunks": len(chunks),
    }


def _process_image(file_path: Path) -> dict:
    img = Image.open(file_path)
    img = preprocess_image_for_ocr(img)
    raw_text = pytesseract.image_to_string(img, config="--psm 6")
    cleaned = clean_text(raw_text)
    metadata = extract_metadata(cleaned, file_path.name, 1)
    chunks = chunk_text(cleaned)

    return {
        "doc_id": file_path.stem,
        "filename": file_path.name,
        "file_path": str(file_path),
        "num_pages": 1,
        "extraction_method": "ocr",
        "raw_text": raw_text,
        "clean_text": cleaned,
        "metadata": metadata,
        "chunks": chunks,
        "num_chunks": len(chunks),
    }


def _process_text(file_path: Path) -> dict:
    raw_text = file_path.read_text(encoding="utf-8", errors="replace")
    cleaned = clean_text(raw_text)
    metadata = extract_metadata(cleaned, file_path.name, 1)
    chunks = chunk_text(cleaned)

    return {
        "doc_id": file_path.stem,
        "filename": file_path.name,
        "file_path": str(file_path),
        "num_pages": 1,
        "extraction_method": "plaintext",
        "raw_text": raw_text,
        "clean_text": cleaned,
        "metadata": metadata,
        "chunks": chunks,
        "num_chunks": len(chunks),
    }


# ─────────────────────────────────────────────
# Save extracted output
# ─────────────────────────────────────────────

def save_extracted(doc_result: dict, output_dir: Optional[Path] = None) -> Path:
    """Persist the extraction result as JSON for downstream use."""
    output_dir = output_dir or config.EXTRACTED_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{doc_result['doc_id']}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc_result, f, indent=2, ensure_ascii=False)
    return out_path


def load_extracted(doc_id: str, extracted_dir: Optional[Path] = None) -> Optional[dict]:
    """Load a previously extracted document by doc_id."""
    extracted_dir = extracted_dir or config.EXTRACTED_DIR
    path = extracted_dir / f"{doc_id}.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def list_extracted(extracted_dir: Optional[Path] = None) -> list[str]:
    """Return all doc_ids that have been extracted."""
    extracted_dir = extracted_dir or config.EXTRACTED_DIR
    return [p.stem for p in extracted_dir.glob("*.json")]
