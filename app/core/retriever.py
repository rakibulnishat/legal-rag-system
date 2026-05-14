"""
Layer 2: Retrieval (RAG)
- Embeds document chunks using sentence-transformers
- Stores/loads a FAISS index on disk
- Given a query, returns top-K ranked chunks with source references
- Builds a prompt-ready context string from retrieved evidence
"""

import json
import pickle
from pathlib import Path
from typing import Optional
import faiss
import numpy as np
from app.config import config


# ─────────────────────────────────────────────
# Embedding backend — TF-IDF (offline) with
# sentence-transformers as optional upgrade
# ─────────────────────────────────────────────

_tfidf_vectorizer = None
_use_tfidf = False

def _try_load_sentence_transformer():
    """Attempt to load sentence-transformers; fall back to TF-IDF if unavailable."""
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(config.EMBEDDING_MODEL)
        return model
    except Exception:
        return None

_st_model = None
_st_attempted = False

def get_embedding_model():
    global _st_model, _st_attempted
    if not _st_attempted:
        _st_attempted = True
        _st_model = _try_load_sentence_transformer()
    return _st_model


def _tfidf_embed(texts: list[str]) -> np.ndarray:
    """
    Offline TF-IDF embedding fallback.
    Fits on first call, reuses fitted vectorizer thereafter.
    Produces dense vectors via SVD truncation (LSA).
    """
    global _tfidf_vectorizer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.pipeline import Pipeline

    # Load corpus from index meta if it exists, to keep vocab stable
    meta_path = config.FAISS_INDEX_DIR / "tfidf_vectorizer.pkl"

    if _tfidf_vectorizer is None:
        if meta_path.exists():
            with open(meta_path, "rb") as f:
                _tfidf_vectorizer = pickle.load(f)
        else:
            # Build a new pipeline
            _tfidf_vectorizer = Pipeline([
                ("tfidf", TfidfVectorizer(
                    max_features=4096,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    strip_accents="unicode",
                )),
                ("svd", TruncatedSVD(n_components=256, random_state=42)),
            ])
            _tfidf_vectorizer.fit(texts)
            config.FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
            with open(meta_path, "wb") as f:
                pickle.dump(_tfidf_vectorizer, f)

    try:
        vecs = _tfidf_vectorizer.transform(texts)
    except Exception:
        # Re-fit if vocab mismatch
        _tfidf_vectorizer.fit(texts)
        vecs = _tfidf_vectorizer.transform(texts)

    return np.array(vecs, dtype="float32")


def embed(texts: list[str]) -> np.ndarray:
    """
    Embed a list of strings → float32 numpy array (N, D).
    Uses sentence-transformers if available, else TF-IDF + SVD.
    """
    model = get_embedding_model()
    if model is not None:
        return model.encode(texts, convert_to_numpy=True, show_progress_bar=False).astype("float32")
    return _tfidf_embed(texts)


# ─────────────────────────────────────────────
# Index paths
# ─────────────────────────────────────────────

def _index_path() -> Path:
    return config.FAISS_INDEX_DIR / "index.faiss"

def _meta_path() -> Path:
    return config.FAISS_INDEX_DIR / "chunk_meta.pkl"


# ─────────────────────────────────────────────
# Index management
# ─────────────────────────────────────────────

def load_index() -> tuple[Optional[faiss.IndexFlatIP], list[dict]]:
    """
    Load FAISS index + chunk metadata from disk.
    Returns (index, chunk_meta_list) or (None, []) if not built yet.
    """
    if not _index_path().exists() or not _meta_path().exists():
        return None, []
    index = faiss.read_index(str(_index_path()))
    with open(_meta_path(), "rb") as f:
        chunk_meta = pickle.load(f)
    return index, chunk_meta


def save_index(index: faiss.IndexFlatIP, chunk_meta: list[dict]):
    """Persist FAISS index and metadata to disk."""
    config.FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(_index_path()))
    with open(_meta_path(), "wb") as f:
        pickle.dump(chunk_meta, f)


def build_index(doc_results: list[dict]) -> tuple[faiss.IndexFlatIP, list[dict]]:
    """
    Build a new FAISS index from a list of processed document dicts.
    Uses inner-product similarity (cosine after normalisation).

    Each entry in chunk_meta stores:
        doc_id, filename, chunk_id, start_word, end_word, text
    """
    all_texts = []
    chunk_meta = []

    for doc in doc_results:
        for chunk in doc.get("chunks", []):
            all_texts.append(chunk["text"])
            chunk_meta.append({
                "doc_id": doc["doc_id"],
                "filename": doc["filename"],
                "chunk_id": chunk["chunk_id"],
                "start_word": chunk["start_word"],
                "end_word": chunk["end_word"],
                "text": chunk["text"],
            })

    if not all_texts:
        raise ValueError("No chunks to index.")

    embeddings = embed(all_texts)
    # Normalise for cosine similarity via inner product
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    save_index(index, chunk_meta)
    return index, chunk_meta


def add_document_to_index(doc_result: dict):
    """
    Incrementally add a single document's chunks to the existing index.
    Creates a new index if none exists yet.
    """
    index, chunk_meta = load_index()

    new_texts = []
    new_meta = []
    for chunk in doc_result.get("chunks", []):
        new_texts.append(chunk["text"])
        new_meta.append({
            "doc_id": doc_result["doc_id"],
            "filename": doc_result["filename"],
            "chunk_id": chunk["chunk_id"],
            "start_word": chunk["start_word"],
            "end_word": chunk["end_word"],
            "text": chunk["text"],
        })

    if not new_texts:
        return

    embeddings = embed(new_texts)
    faiss.normalize_L2(embeddings)

    if index is None:
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        chunk_meta = []

    index.add(embeddings)
    chunk_meta.extend(new_meta)
    save_index(index, chunk_meta)


# ─────────────────────────────────────────────
# Retrieval
# ─────────────────────────────────────────────

def retrieve(
    query: str,
    top_k: int = None,
    doc_ids: Optional[list[str]] = None,
) -> list[dict]:
    """
    Retrieve top-K chunks for a query string.

    Args:
        query:   The drafting task or question.
        top_k:   Number of results to return (defaults to config.TOP_K_CHUNKS).
        doc_ids: If provided, restrict retrieval to these document IDs only.

    Returns:
        List of chunk dicts with added 'score' and 'rank' fields.
    """
    top_k = top_k or config.TOP_K_CHUNKS
    index, chunk_meta = load_index()

    if index is None or not chunk_meta:
        return []

    query_emb = embed([query])
    faiss.normalize_L2(query_emb)

    # Search more broadly if filtering by doc_ids
    search_k = top_k * 5 if doc_ids else top_k
    search_k = min(search_k, index.ntotal)

    scores, indices = index.search(query_emb, search_k)

    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
        if idx < 0 or idx >= len(chunk_meta):
            continue
        meta = chunk_meta[idx].copy()
        meta["score"] = float(score)
        meta["rank"] = rank

        if doc_ids and meta["doc_id"] not in doc_ids:
            continue

        results.append(meta)
        if len(results) >= top_k:
            break

    return results


# ─────────────────────────────────────────────
# Context builder
# ─────────────────────────────────────────────

def build_context(chunks: list[dict]) -> str:
    """
    Format retrieved chunks into a prompt-ready evidence block.
    Each chunk is labelled with its source document and chunk ID
    so the model can cite it inline.
    """
    if not chunks:
        return "No relevant evidence found in the provided documents."

    lines = ["=== RETRIEVED EVIDENCE ===\n"]
    for chunk in chunks:
        ref = f"[{chunk['doc_id']}::chunk{chunk['chunk_id']}]"
        lines.append(f"{ref} (score: {chunk['score']:.3f})")
        lines.append(chunk["text"])
        lines.append("")

    lines.append("=== END OF EVIDENCE ===")
    return "\n".join(lines)


def get_index_stats() -> dict:
    """Return basic stats about the current FAISS index."""
    index, chunk_meta = load_index()
    if index is None:
        return {"indexed": False, "total_chunks": 0, "total_docs": 0}
    doc_ids = {m["doc_id"] for m in chunk_meta}
    return {
        "indexed": True,
        "total_chunks": index.ntotal,
        "total_docs": len(doc_ids),
        "doc_ids": list(doc_ids),
    }
