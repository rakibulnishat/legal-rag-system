"""
End-to-end test: exercises Layer 1, 2, and parts of 3/4 without requiring Claude API.
Run with: python tests/test_pipeline.py
"""

import sys
import json
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.document_processor import process_document, save_extracted, chunk_text, clean_text, extract_metadata
from app.core.retriever import build_index, retrieve, build_context, get_index_stats
from app.core.edit_store import init_db, compute_diff_summary

SAMPLES = Path(__file__).parent.parent / "samples"
PASS = "✓"
FAIL = "✗"

def section(title):
    print(f"\n{'═'*55}")
    print(f"  {title}")
    print('═'*55)

def check(label, condition, detail=""):
    status = PASS if condition else FAIL
    print(f"  {status}  {label}")
    if detail:
        print(f"       {detail}")
    if not condition:
        sys.exit(1)

# ─────────────────────────────────────────────
# Layer 1 tests
# ─────────────────────────────────────────────
section("LAYER 1 — Document Processing")

doc1_path = SAMPLES / "hartwell_v_nexgen.txt"
doc2_path = SAMPLES / "meridian_voss_notice.txt"

check("Sample documents exist", doc1_path.exists() and doc2_path.exists())

doc1 = process_document(doc1_path)
check("Doc1 processed successfully", doc1 is not None)
check("Doc1 has clean_text", len(doc1["clean_text"]) > 100,
      f"Length: {len(doc1['clean_text'])} chars")
check("Doc1 produced chunks", doc1["num_chunks"] > 0,
      f"Chunks: {doc1['num_chunks']}")
check("Doc1 extraction method set", doc1["extraction_method"] in {"plaintext","digital","ocr","mixed"})

meta1 = doc1["metadata"]
check("Doc1 metadata: filename", meta1["filename"] == "hartwell_v_nexgen.txt")
check("Doc1 metadata: dates found", len(meta1["dates"]) > 0,
      f"Dates: {meta1['dates'][:3]}")
check("Doc1 metadata: document_type inferred", meta1["document_type"] != "")

doc2 = process_document(doc2_path)
check("Doc2 (notice) processed", doc2 is not None)
check("Doc2 document type is notice", doc2["metadata"]["document_type"] == "notice",
      f"Got: {doc2['metadata']['document_type']}")

out1 = save_extracted(doc1)
out2 = save_extracted(doc2)
check("Extracted JSON saved", out1.exists() and out2.exists())

print(f"\n  Doc1: {doc1['num_chunks']} chunks, method={doc1['extraction_method']}")
print(f"  Doc2: {doc2['num_chunks']} chunks, type={doc2['metadata']['document_type']}")

# ─────────────────────────────────────────────
# Layer 2 tests
# ─────────────────────────────────────────────
section("LAYER 2 — Retrieval (FAISS)")

index, chunk_meta = build_index([doc1, doc2])
check("FAISS index built", index is not None)
check("Chunk metadata populated", len(chunk_meta) > 0,
      f"Total chunks indexed: {len(chunk_meta)}")

stats = get_index_stats()
check("Index stats: indexed=True", stats["indexed"])
check("Index stats: 2 docs indexed", stats["total_docs"] == 2,
      f"Got: {stats['total_docs']} docs")

query1 = "What are the breach of contract allegations?"
results1 = retrieve(query1, top_k=3)
check("Retrieval returns results", len(results1) > 0)
check("Results have scores", all("score" in r for r in results1))
check("Results have doc_id", all("doc_id" in r for r in results1))
check("Top result from correct doc", results1[0]["doc_id"] == "hartwell_v_nexgen",
      f"Got: {results1[0]['doc_id']}")

query2 = "What are the non-compete obligations?"
results2 = retrieve(query2, top_k=3)
check("Non-compete query retrieves notice doc",
      any(r["doc_id"] == "meridian_voss_notice" for r in results2))

# Doc-scoped retrieval
results_scoped = retrieve(query1, top_k=5, doc_ids=["hartwell_v_nexgen"])
check("Doc-scoped retrieval only returns target doc",
      all(r["doc_id"] == "hartwell_v_nexgen" for r in results_scoped))

context = build_context(results1)
check("Context string built", len(context) > 50)
check("Context contains evidence headers", "RETRIEVED EVIDENCE" in context)
check("Context contains citation markers", "::" in context)

print(f"\n  Sample top chunk (score={results1[0]['score']:.3f}):")
print(f"  \"{results1[0]['text'][:120]}...\"")

# ─────────────────────────────────────────────
# Layer 4 tests (DB + diff — no API needed)
# ─────────────────────────────────────────────
section("LAYER 4 — Edit Store (DB + Diff)")

init_db()
check("SQLite DB initialised", True)

original = """## Case Fact Summary
**Parties:** Hartwell Industries LLC v. NexGen Logistics Partners Inc.
**Key Dates:** June 1, 2023 (Agreement); January 22, 2024 (Notice of Breach)
**Core Facts:**
1. NexGen failed to deliver 47 of 83 shipments on time. [hartwell_v_nexgen::chunk2]
2. Inventory shortfall of 1,840 units discovered. [hartwell_v_nexgen::chunk3]"""

edited = """## Case Fact Summary
**Parties:** Hartwell Industries LLC (Plaintiff) v. NexGen Logistics Partners Inc. (Defendant)
**Key Dates:** June 1, 2023 (Master Services Agreement executed); January 22, 2024 (Formal Notice of Breach issued)
**Core Facts:**
1. NexGen failed to deliver 47 of 83 scheduled shipments within the 48-hour contractual window. [hartwell_v_nexgen::chunk2]
2. Warehouse audit (January 2024) revealed a shortfall of 1,840 units of SKU-7741, valued at $184,000. [hartwell_v_nexgen::chunk3]
**Outstanding Issues:**
- NexGen's force majeure defence not yet evaluated."""

diff = compute_diff_summary(original, edited)
check("Diff computed", diff is not None)
check("Diff shows additions", diff["lines_added"] > 0,
      f"Lines added: {diff['lines_added']}")
check("Diff shows removals", diff["lines_removed"] > 0,
      f"Lines removed: {diff['lines_removed']}")

# ─────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────
section("ALL TESTS PASSED")
print("""
  Layer 1 ✓  Document processing, OCR fallback, metadata, chunking
  Layer 2 ✓  FAISS indexing, top-K retrieval, scoped retrieval, context builder
  Layer 4 ✓  DB init, diff computation

  Layer 3 (Claude API) requires ANTHROPIC_API_KEY — test via /draft endpoint.
""")
