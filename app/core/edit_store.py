"""
Layer 4: Improvement from Operator Edits
- Captures original draft + operator-edited version
- Diffs them to extract reusable edit patterns
- Stores patterns in SQLite
- Retrieves relevant patterns for future draft requests (few-shot injection)
"""

import difflib
import json
import re
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional
from openai import OpenAI
from app.config import config


# ─────────────────────────────────────────────
# Database setup
# ─────────────────────────────────────────────

def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(config.EDIT_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they don't exist."""
    with get_db() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS drafts (
                draft_id    TEXT PRIMARY KEY,
                draft_type  TEXT NOT NULL,
                query       TEXT NOT NULL,
                draft_text  TEXT NOT NULL,
                doc_ids     TEXT,
                created_at  TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS edits (
                edit_id         TEXT PRIMARY KEY,
                draft_id        TEXT NOT NULL,
                original_text   TEXT NOT NULL,
                edited_text     TEXT NOT NULL,
                diff_summary    TEXT,
                submitted_at    TEXT NOT NULL,
                FOREIGN KEY (draft_id) REFERENCES drafts(draft_id)
            );

            CREATE TABLE IF NOT EXISTS edit_patterns (
                pattern_id          TEXT PRIMARY KEY,
                edit_id             TEXT NOT NULL,
                draft_type          TEXT NOT NULL,
                pattern_description TEXT NOT NULL,
                before_snippet      TEXT,
                after_snippet       TEXT,
                keywords            TEXT,
                created_at          TEXT NOT NULL,
                FOREIGN KEY (edit_id) REFERENCES edits(edit_id)
            );
        """)


# ─────────────────────────────────────────────
# Draft persistence
# ─────────────────────────────────────────────

def save_draft(draft_result: dict) -> str:
    """
    Save a generated draft to the DB.
    Returns the draft_id (UUID).
    """
    draft_id = str(uuid.uuid4())
    doc_ids = json.dumps([c["doc_id"] for c in draft_result.get("chunks_used", [])])

    with get_db() as conn:
        conn.execute(
            """INSERT INTO drafts
               (draft_id, draft_type, query, draft_text, doc_ids, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                draft_id,
                draft_result["draft_type"],
                draft_result["query"],
                draft_result["draft_text"],
                doc_ids,
                datetime.utcnow().isoformat(),
            ),
        )
    return draft_id


def get_draft(draft_id: str) -> Optional[dict]:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM drafts WHERE draft_id = ?", (draft_id,)
        ).fetchone()
    return dict(row) if row else None


# ─────────────────────────────────────────────
# Diff utilities
# ─────────────────────────────────────────────

def compute_diff_summary(original: str, edited: str) -> dict:
    """
    Produce a human-readable diff summary between original and edited draft.
    Returns {added_lines, removed_lines, changed_sections, diff_text}.
    """
    orig_lines = original.splitlines(keepends=True)
    edit_lines = edited.splitlines(keepends=True)

    diff = list(difflib.unified_diff(orig_lines, edit_lines, lineterm=""))

    added = [l[1:].strip() for l in diff if l.startswith("+") and not l.startswith("+++")]
    removed = [l[1:].strip() for l in diff if l.startswith("-") and not l.startswith("---")]

    # Identify changed sections by heading
    section_re = re.compile(r"^#{1,3}\s+.+", re.MULTILINE)
    changed_sections = []
    for heading in section_re.findall(original):
        if heading not in edited:
            changed_sections.append(heading)

    return {
        "added_lines": added[:20],
        "removed_lines": removed[:20],
        "changed_sections": changed_sections,
        "diff_text": "".join(diff)[:3000],
        "lines_added": len(added),
        "lines_removed": len(removed),
    }


# ─────────────────────────────────────────────
# Pattern extraction via Grok
# ─────────────────────────────────────────────

def extract_patterns_with_claude(
    original_text: str,
    edited_text: str,
    diff_summary: dict,
    draft_type: str,
) -> list[dict]:
    """
    Use Grok to identify reusable edit patterns from the diff.
    Returns a list of pattern dicts: {description, before_snippet, after_snippet, keywords}.
    """
    client = OpenAI(
        api_key=config.GROK_API_KEY,
        base_url=config.GROK_BASE_URL,
    )

    system = """You are an AI assistant that analyses edits made by legal professionals to AI-generated drafts.
Your job is to extract REUSABLE patterns from these edits — things that should be applied to ALL future drafts of the same type.

Return a JSON array of patterns. Each pattern must have:
- "description": one sentence describing what should always be done
- "before_snippet": a short representative excerpt (max 200 chars) of what the AI wrote
- "after_snippet": a short representative excerpt (max 200 chars) of the improved version
- "keywords": list of 2-5 topic keywords this pattern applies to

Return ONLY valid JSON, no markdown fences, no explanation."""

    user = f"""Draft type: {draft_type}

ORIGINAL DRAFT:
{original_text[:1500]}

EDITED DRAFT:
{edited_text[:1500]}

DIFF SUMMARY:
Lines added: {diff_summary['lines_added']}
Lines removed: {diff_summary['lines_removed']}
Sample additions: {diff_summary['added_lines'][:5]}
Sample removals: {diff_summary['removed_lines'][:5]}

Extract 1-4 reusable patterns from these edits."""

    response = client.chat.completions.create(
        model=config.GROK_MODEL,
        max_tokens=1024,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )

    raw = response.choices[0].message.content.strip()
    # Strip markdown fences if present
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()

    try:
        patterns = json.loads(raw)
        if isinstance(patterns, dict):
            patterns = [patterns]
        return patterns
    except json.JSONDecodeError:
        # Fallback: return a generic pattern from the diff
        return [{
            "description": "Apply operator editing style to future drafts",
            "before_snippet": diff_summary["removed_lines"][0] if diff_summary["removed_lines"] else "",
            "after_snippet": diff_summary["added_lines"][0] if diff_summary["added_lines"] else "",
            "keywords": ["general", draft_type],
        }]


# ─────────────────────────────────────────────
# Main edit submission
# ─────────────────────────────────────────────

def submit_edit(draft_id: str, edited_text: str) -> dict:
    """
    Full Layer 4 pipeline for a single operator edit submission.

    1. Load original draft
    2. Compute diff
    3. Extract patterns via Grok
    4. Store everything in DB

    Returns summary of what was learned.
    """
    draft = get_draft(draft_id)
    if not draft:
        raise ValueError(f"Draft {draft_id} not found.")

    original_text = draft["draft_text"]
    draft_type = draft["draft_type"]

    # Diff
    diff_summary = compute_diff_summary(original_text, edited_text)

    # Save edit record
    edit_id = str(uuid.uuid4())
    with get_db() as conn:
        conn.execute(
            """INSERT INTO edits
               (edit_id, draft_id, original_text, edited_text, diff_summary, submitted_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                edit_id,
                draft_id,
                original_text,
                edited_text,
                json.dumps(diff_summary),
                datetime.utcnow().isoformat(),
            ),
        )

    # Extract patterns
    patterns = extract_patterns_with_claude(
        original_text, edited_text, diff_summary, draft_type
    )

    # Save patterns
    saved_patterns = []
    with get_db() as conn:
        for p in patterns:
            pattern_id = str(uuid.uuid4())
            keywords = json.dumps(p.get("keywords", []))
            conn.execute(
                """INSERT INTO edit_patterns
                   (pattern_id, edit_id, draft_type, pattern_description,
                    before_snippet, after_snippet, keywords, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    pattern_id,
                    edit_id,
                    draft_type,
                    p.get("description", ""),
                    p.get("before_snippet", ""),
                    p.get("after_snippet", ""),
                    keywords,
                    datetime.utcnow().isoformat(),
                ),
            )
            saved_patterns.append({
                "pattern_id": pattern_id,
                **p,
            })

    return {
        "edit_id": edit_id,
        "draft_id": draft_id,
        "diff_summary": diff_summary,
        "patterns_extracted": len(saved_patterns),
        "patterns": saved_patterns,
    }


# ─────────────────────────────────────────────
# Pattern retrieval for few-shot injection
# ─────────────────────────────────────────────

def get_relevant_patterns(
    draft_type: str,
    query: str,
    limit: int = 3,
) -> list[dict]:
    """
    Retrieve the most relevant stored patterns for a given draft type and query.
    Simple keyword-overlap scoring — no embedding needed here.
    """
    with get_db() as conn:
        rows = conn.execute(
            """SELECT * FROM edit_patterns
               WHERE draft_type = ?
               ORDER BY created_at DESC
               LIMIT 20""",
            (draft_type,),
        ).fetchall()

    if not rows:
        return []

    query_words = set(query.lower().split())
    scored = []
    for row in rows:
        row = dict(row)
        keywords = json.loads(row.get("keywords", "[]"))
        kw_set = set(k.lower() for k in keywords)
        overlap = len(query_words & kw_set)
        scored.append((overlap, row))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in scored[:limit]]


def list_patterns(draft_type: Optional[str] = None) -> list[dict]:
    """List all stored patterns, optionally filtered by draft type."""
    with get_db() as conn:
        if draft_type:
            rows = conn.execute(
                "SELECT * FROM edit_patterns WHERE draft_type = ? ORDER BY created_at DESC",
                (draft_type,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM edit_patterns ORDER BY created_at DESC"
            ).fetchall()
    return [dict(r) for r in rows]


# Initialise DB on import
init_db()