"""
Layer 3: Draft Generation
- Builds grounded prompts from retrieved evidence + edit history
- Calls Claude API with the context
- Returns structured draft with inline citation markers
- Supports multiple draft types: fact_summary, internal_memo, notice_summary, checklist
"""

import re
from typing import Optional
import anthropic
from app.config import config
from app.core.retriever import retrieve, build_context

# ─────────────────────────────────────────────
# Draft type system prompts
# ─────────────────────────────────────────────

DRAFT_SYSTEM_PROMPTS = {
    "fact_summary": """You are a legal analyst at Pearson Specter Litt. Your task is to write a concise Case Fact Summary based ONLY on the provided evidence passages.

Structure your output as:
## Case Fact Summary
**Parties:** [names from evidence]
**Key Dates:** [dates from evidence]
**Core Facts:** [numbered list of key facts, each cited]
**Outstanding Issues:** [gaps or unclear points]

Rules:
- Every factual claim must end with a citation in the format [doc_id::chunkN]
- Do NOT invent facts not supported by the evidence
- If information is absent from the evidence, state "Not found in documents"
- Be concise and precise""",

    "internal_memo": """You are a senior associate at Pearson Specter Litt. Write an internal memo based ONLY on the provided evidence passages.

Structure your output as:
## INTERNAL MEMORANDUM
**TO:** [recipient role]
**FROM:** [author role]
**RE:** [subject from evidence]
**DATE:** [date from evidence or "See documents"]

**Summary:**
[2-3 sentence overview]

**Key Findings:**
[numbered findings, each cited]

**Recommended Next Steps:**
[action items grounded in evidence]

Rules:
- Every finding must end with a citation [doc_id::chunkN]
- Do NOT speculate beyond the evidence
- Flag any gaps explicitly""",

    "notice_summary": """You are a legal analyst. Summarise the notice-related content from the provided evidence.

Structure your output as:
## Notice Summary
**Notice Type:** [from evidence]
**Issuing Party:** [from evidence]
**Receiving Party:** [from evidence]
**Key Requirements:** [bulleted, each cited]
**Deadlines:** [from evidence]
**Consequences of Non-Compliance:** [from evidence]

Rules:
- Cite every claim [doc_id::chunkN]
- Do NOT invent obligations not in the evidence""",

    "checklist": """You are a legal analyst. Generate a document checklist based on the provided evidence.

Structure your output as:
## Document Checklist
**Matter:** [from evidence]

| # | Item | Status | Source |
|---|------|--------|--------|
| 1 | [item] | Present / Missing | [doc_id::chunkN] |

**Notes:**
[observations about document completeness]

Rules:
- Only list items evidenced or clearly implied by the documents
- Mark items as Present only when supported by a citation""",
}

DEFAULT_DRAFT_TYPE = "fact_summary"


# ─────────────────────────────────────────────
# Prompt builder
# ─────────────────────────────────────────────

def build_prompt(
    query: str,
    context: str,
    few_shot_examples: Optional[list[dict]] = None,
) -> str:
    """
    Assemble the user-turn prompt from:
    - The drafting task/query
    - Retrieved evidence context
    - Optional few-shot edit examples from the improvement loop
    """
    parts = []

    if few_shot_examples:
        parts.append("=== EXAMPLES FROM PAST OPERATOR EDITS ===")
        for i, ex in enumerate(few_shot_examples, 1):
            parts.append(f"\nExample {i}:")
            parts.append(f"Pattern: {ex.get('pattern_description', '')}")
            if ex.get("before_snippet"):
                parts.append(f"Before: {ex['before_snippet'][:300]}")
            if ex.get("after_snippet"):
                parts.append(f"After:  {ex['after_snippet'][:300]}")
        parts.append("\nApply these patterns to your draft below.\n")

    parts.append(context)
    parts.append(f"\n=== DRAFTING TASK ===\n{query}")
    parts.append("\nGenerate the draft now, grounding every claim in the evidence above.")

    return "\n".join(parts)


# ─────────────────────────────────────────────
# Citation resolver
# ─────────────────────────────────────────────

def resolve_citations(draft_text: str, chunks: list[dict]) -> list[dict]:
    """
    Find all [doc_id::chunkN] citation markers in the draft
    and resolve them to the actual source text.
    """
    pattern = r"\[([^\]:]+)::chunk(\d+)\]"
    found = re.findall(pattern, draft_text)

    chunk_lookup = {
        (c["doc_id"], c["chunk_id"]): c for c in chunks
    }

    resolved = []
    seen = set()
    for doc_id, chunk_id_str in found:
        key = (doc_id, int(chunk_id_str))
        if key in seen:
            continue
        seen.add(key)
        chunk = chunk_lookup.get(key)
        resolved.append({
            "citation": f"[{doc_id}::chunk{chunk_id_str}]",
            "doc_id": doc_id,
            "chunk_id": int(chunk_id_str),
            "source_text": chunk["text"][:400] + "..." if chunk else "Source not found",
            "filename": chunk["filename"] if chunk else doc_id,
        })

    return resolved


# ─────────────────────────────────────────────
# Main generator
# ─────────────────────────────────────────────

def generate_draft(
    query: str,
    draft_type: str = DEFAULT_DRAFT_TYPE,
    doc_ids: Optional[list[str]] = None,
    top_k: Optional[int] = None,
    few_shot_examples: Optional[list[dict]] = None,
) -> dict:
    """
    Full Layer 3 pipeline.

    Args:
        query:              The drafting task description.
        draft_type:         One of fact_summary, internal_memo, notice_summary, checklist.
        doc_ids:            Restrict retrieval to these documents.
        top_k:              Override number of retrieved chunks.
        few_shot_examples:  Edit patterns from Layer 4 to inject.

    Returns:
        {
          draft_type, query, draft_text,
          chunks_used, citations, model, usage
        }
    """
    if draft_type not in DRAFT_SYSTEM_PROMPTS:
        draft_type = DEFAULT_DRAFT_TYPE

    # Retrieve evidence
    chunks = retrieve(query=query, top_k=top_k, doc_ids=doc_ids)
    context = build_context(chunks)

    # Build prompt
    user_prompt = build_prompt(
        query=query,
        context=context,
        few_shot_examples=few_shot_examples,
    )

    # Call Claude
    # Call Grok via OpenAI-compatible API
    from openai import OpenAI
    client = OpenAI(
        api_key=config.GROK_API_KEY,
        base_url=config.GROK_BASE_URL,
    )
    response = client.chat.completions.create(
        model=config.GROK_MODEL,
        max_tokens=2048,
        messages=[
            {"role": "system", "content": DRAFT_SYSTEM_PROMPTS[draft_type]},
            {"role": "user", "content": user_prompt},
        ],
    )

    draft_text = response.choices[0].message.content

    # Resolve citations
    citations = resolve_citations(draft_text, chunks)

    return {
        "draft_type": draft_type,
        "query": query,
        "draft_text": draft_text,
        "chunks_used": chunks,
        "citations": citations,
        "model": config.GROK_MODEL,
        "usage": {
    "input_tokens": response.usage.prompt_tokens,
    "output_tokens": response.usage.completion_tokens,
},
    }
