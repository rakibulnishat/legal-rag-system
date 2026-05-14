"""
FastAPI application — wraps all four layers behind REST endpoints.
"""

import shutil
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from app.config import config
from app.core.document_processor import process_document, save_extracted, load_extracted, list_extracted
from app.core.retriever import add_document_to_index, retrieve, get_index_stats
from app.core.draft_generator import generate_draft
from app.core.edit_store import save_draft, submit_edit, get_draft, get_relevant_patterns, list_patterns

app = FastAPI(
    title="Legal RAG System — Pearson Specter Litt",
    description="Document ingestion, grounded retrieval, draft generation, and improvement from edits.",
    version="1.0.0",
)


# ─────────────────────────────────────────────
# Request/Response models
# ─────────────────────────────────────────────

class DraftRequest(BaseModel):
    query: str
    draft_type: str = "fact_summary"   # fact_summary | internal_memo | notice_summary | checklist
    doc_ids: Optional[list[str]] = None
    top_k: Optional[int] = None
    use_edit_patterns: bool = True


class EditRequest(BaseModel):
    draft_id: str
    edited_text: str


# ─────────────────────────────────────────────
# Health
# ─────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "index": get_index_stats()}


# ─────────────────────────────────────────────
# Layer 1: Document upload + processing
# ─────────────────────────────────────────────

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Accept a document (PDF, image, txt), run Layer 1 processing,
    embed and index it (Layer 2), return extraction summary.
    """
    suffix = Path(file.filename).suffix.lower()
    allowed = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".txt", ".md"}
    if suffix not in allowed:
        raise HTTPException(400, f"Unsupported file type: {suffix}")

    # Save upload
    dest = config.DOCS_DIR / file.filename
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        # Layer 1: extract
        doc_result = process_document(dest)
        save_extracted(doc_result)

        # Layer 2: index
        add_document_to_index(doc_result)

    except Exception as e:
        raise HTTPException(500, f"Processing failed: {str(e)}")

    return {
        "doc_id": doc_result["doc_id"],
        "filename": doc_result["filename"],
        "num_pages": doc_result["num_pages"],
        "num_chunks": doc_result["num_chunks"],
        "extraction_method": doc_result["extraction_method"],
        "metadata": doc_result["metadata"],
    }


@app.get("/documents")
def list_documents():
    """List all processed documents."""
    doc_ids = list_extracted()
    docs = []
    for doc_id in doc_ids:
        d = load_extracted(doc_id)
        if d:
            docs.append({
                "doc_id": d["doc_id"],
                "filename": d["filename"],
                "num_pages": d["num_pages"],
                "num_chunks": d["num_chunks"],
                "extraction_method": d["extraction_method"],
                "document_type": d["metadata"].get("document_type"),
            })
    return {"documents": docs, "total": len(docs)}


@app.get("/documents/{doc_id}")
def get_document(doc_id: str):
    """Get full extraction result for a document."""
    doc = load_extracted(doc_id)
    if not doc:
        raise HTTPException(404, f"Document {doc_id} not found.")
    return doc


# ─────────────────────────────────────────────
# Layer 2: Retrieval inspection
# ─────────────────────────────────────────────

@app.get("/retrieve")
def retrieve_chunks(query: str, top_k: int = 5, doc_id: Optional[str] = None):
    """
    Retrieve top-K evidence chunks for a query.
    Useful for inspecting what evidence supports a draft.
    """
    doc_ids = [doc_id] if doc_id else None
    chunks = retrieve(query=query, top_k=top_k, doc_ids=doc_ids)
    return {"query": query, "chunks": chunks, "total": len(chunks)}


@app.get("/index/stats")
def index_stats():
    return get_index_stats()


# ─────────────────────────────────────────────
# Layer 3: Draft generation
# ─────────────────────────────────────────────

@app.post("/draft")
def create_draft(req: DraftRequest):
    """
    Generate a grounded legal draft.
    Automatically injects relevant edit patterns if use_edit_patterns=True.
    """
    # Layer 4 injection: fetch relevant patterns
    few_shot = None
    if req.use_edit_patterns:
        few_shot = get_relevant_patterns(req.draft_type, req.query)

    result = generate_draft(
        query=req.query,
        draft_type=req.draft_type,
        doc_ids=req.doc_ids,
        top_k=req.top_k,
        few_shot_examples=few_shot if few_shot else None,
    )

    # Persist draft for edit capture
    draft_id = save_draft(result)

    return {
        "draft_id": draft_id,
        "draft_type": result["draft_type"],
        "query": result["query"],
        "draft_text": result["draft_text"],
        "citations": result["citations"],
        "chunks_used": len(result["chunks_used"]),
        "patterns_applied": len(few_shot) if few_shot else 0,
        "usage": result["usage"],
    }


@app.get("/draft/{draft_id}")
def fetch_draft(draft_id: str):
    """Retrieve a previously generated draft."""
    draft = get_draft(draft_id)
    if not draft:
        raise HTTPException(404, f"Draft {draft_id} not found.")
    return draft


# ─────────────────────────────────────────────
# Layer 4: Operator edit submission
# ─────────────────────────────────────────────

@app.post("/edit")
def submit_operator_edit(req: EditRequest):
    """
    Submit an operator-edited draft. Triggers:
    - Diff computation
    - Pattern extraction via Claude
    - Storage of reusable edit patterns
    """
    try:
        result = submit_edit(req.draft_id, req.edited_text)
    except ValueError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        raise HTTPException(500, f"Edit processing failed: {str(e)}")
    return result


@app.get("/patterns")
def get_patterns(draft_type: Optional[str] = None):
    """List all learned edit patterns, optionally filtered by draft type."""
    patterns = list_patterns(draft_type)
    return {"patterns": patterns, "total": len(patterns)}
