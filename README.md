# Legal RAG System — Pearson Specter Litt

An internal workflow that ingests messy legal documents, extracts usable information, performs grounded retrieval, generates draft outputs, and improves over time from operator edits.

---

## Quick Start

```bash
# 1. Clone and install
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY

# 3. Run tests (no API key needed for layers 1, 2, 4)
python tests/test_pipeline.py

# 4. Start the API server
python main.py
# → http://localhost:8000
# → http://localhost:8000/docs  (Swagger UI)
```

---

## Architecture

```
┌─────────────────────────────────────────────────┐
│  Layer 1: Document Processing                   │
│  pdfplumber (digital) + pytesseract (scanned)   │
│  → clean text + metadata + chunks               │
└────────────────────┬────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────┐
│  Layer 2: Retrieval (RAG)                       │
│  sentence-transformers / TF-IDF → FAISS index   │
│  → top-K ranked evidence chunks                 │
└────────────────────┬────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────┐
│  Layer 3: Draft Generation                      │
│  Claude API (claude-sonnet-4) + grounded prompt │
│  → structured draft with [doc::chunk] citations │
└────────────────────┬────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────┐
│  Layer 4: Improvement from Operator Edits       │
│  diff + Claude pattern extraction → SQLite      │
│  → few-shot injection into future prompts       │
└─────────────────────────────────────────────────┘
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/upload` | Upload and process a document |
| GET | `/documents` | List all processed documents |
| GET | `/documents/{doc_id}` | Full extraction result |
| GET | `/retrieve?query=...` | Inspect retrieved evidence chunks |
| GET | `/index/stats` | FAISS index statistics |
| POST | `/draft` | Generate a grounded draft |
| GET | `/draft/{draft_id}` | Retrieve a past draft |
| POST | `/edit` | Submit operator edit → learn patterns |
| GET | `/patterns` | List all learned edit patterns |

### Example: Upload a document
```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@samples/hartwell_v_nexgen.txt"
```

### Example: Generate a draft
```bash
curl -X POST http://localhost:8000/draft \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Summarise the breach of contract allegations and damages",
    "draft_type": "fact_summary",
    "use_edit_patterns": true
  }'
```

### Example: Submit operator edit
```bash
curl -X POST http://localhost:8000/edit \
  -H "Content-Type: application/json" \
  -d '{
    "draft_id": "<draft_id from /draft response>",
    "edited_text": "## Case Fact Summary\n..."
  }'
```

---

## Draft Types

| Type | Description |
|------|-------------|
| `fact_summary` | Case fact summary with parties, dates, key facts |
| `internal_memo` | Internal memo with findings and next steps |
| `notice_summary` | Notice summary with requirements and deadlines |
| `checklist` | Document checklist with presence/absence status |

---

## Document Support

| Format | Method |
|--------|--------|
| Digital PDF | pdfplumber direct extraction |
| Scanned PDF | pytesseract OCR (300 DPI, contrast enhanced) |
| Image (PNG/JPG/TIFF) | pytesseract OCR |
| Plain text / Markdown | Direct read |

Mixed documents (some digital pages, some scanned) are handled automatically per page.

---

## Project Structure

```
legal_rag/
├── main.py                    # FastAPI entry point
├── requirements.txt
├── .env.example
├── app/
│   ├── config.py              # Environment config
│   ├── api/
│   │   └── routes.py          # All FastAPI endpoints
│   └── core/
│       ├── document_processor.py   # Layer 1
│       ├── retriever.py            # Layer 2
│       ├── draft_generator.py      # Layer 3
│       └── edit_store.py           # Layer 4
├── data/
│   ├── docs/                  # Uploaded documents
│   ├── extracted/             # JSON extraction results
│   ├── faiss_index/           # FAISS index + metadata
│   └── edits.db               # SQLite edit store
├── samples/                   # Sample legal documents
│   ├── hartwell_v_nexgen.txt
│   └── meridian_voss_notice.txt
└── tests/
    └── test_pipeline.py       # End-to-end tests
```

---

## Assumptions and Tradeoffs

### Embedding model
**Default:** `all-MiniLM-L6-v2` via sentence-transformers (requires internet on first run to download ~80MB model).
**Offline fallback:** TF-IDF + SVD (LSA) via scikit-learn — no network needed, works well for keyword-heavy legal text. The system detects automatically which is available.

### Chunking strategy
Word-based sliding window (512 words, 50-word overlap). Legal documents tend to have long dense paragraphs, so word-count chunking is more stable than token-count chunking without a tokenizer. For production, consider token-based chunking aligned to the LLM's context window.

### FAISS index type
`IndexFlatIP` (exact inner product after L2 normalisation = cosine similarity). Exact search is appropriate at legal document scale (hundreds to low thousands of chunks). For very large corpora, swap to `IndexIVFFlat` or `IndexHNSWFlat`.

### Edit pattern extraction
Claude is used to identify reusable patterns from operator diffs. Pattern retrieval uses keyword overlap (not semantic search) for simplicity and speed. For production, embed patterns and use semantic similarity for retrieval.

### Grounding enforcement
The system prompts explicitly instruct the model to cite every claim and flag missing information. It cannot enforce zero hallucination — human review remains essential. Citations allow operators to verify every claim against source material.

### SQLite
Suitable for single-instance deployment. For multi-user production use, swap to PostgreSQL.

---

## Evaluation

### Layer 1 — Document Processing
- Automated: `tests/test_pipeline.py` verifies extraction, metadata, chunking
- Manual: compare `data/extracted/*.json` clean_text against source document

### Layer 2 — Retrieval
- Automated: top-result doc_id assertions in test suite
- Manual: call `GET /retrieve?query=...` and verify chunk relevance

### Layer 3 — Draft Quality
- Manual: review citation accuracy — every `[doc_id::chunkN]` should be traceable to source
- Check: does the draft flag missing info rather than hallucinate?

### Layer 4 — Improvement Loop
- Submit the same query before and after several edits
- Compare patterns listed at `GET /patterns`
- Verify that `patterns_applied` count increases in subsequent `/draft` responses
