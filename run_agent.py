from __future__ import annotations

import os
import sys
import json
import asyncio
import argparse
from typing import Any, Dict, List, Optional
from datetime import datetime, UTC
from pathlib import Path

from agents import Agent, Runner, function_tool
from agents.exceptions import MaxTurnsExceeded
from agents.stream_events import RunItemStreamEvent, RawResponsesStreamEvent

from db_core import (
    list_documents_backend,
    search_pages_backend,
    read_page_backend,
    nearby_pages_backend,
)

LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(parents=True, exist_ok=True)

def _now_slug() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace(":", "-")

def _open_log_files(prefix: Optional[str] = None):
    ts = prefix or _now_slug()
    txt_path = LOGS_DIR / f"{ts}.log"
    jsonl_path = LOGS_DIR / f"{ts}.jsonl"
    return ts, txt_path, jsonl_path

def _write_txt_line(fp, line: str):
    fp.write(line.rstrip() + "\n")

def safe_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (bytes, bytearray)):
        try:
            return obj.decode("utf-8", errors="replace")
        except Exception:
            return str(obj)
    if isinstance(obj, dict):
        return {str(k): safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [safe_json(x) for x in obj]
    text = getattr(obj, "text", None)
    if isinstance(text, str):
        return text
    content = getattr(obj, "content", None)
    if isinstance(content, str):
        return content
    arguments = getattr(obj, "arguments", None)
    output = getattr(obj, "output", None)
    if arguments is not None or output is not None:
        return {"arguments": safe_json(arguments), "output": safe_json(output)}
    return str(obj)

def _jsonl(fp, obj: Any):
    fp.write(json.dumps(safe_json(obj), ensure_ascii=False) + "\n")

_SEARCH_BUDGET: Dict[str, int] = {"count": 0, "limit": 3}

def _reset_budget(limit: int = 3) -> None:
    _SEARCH_BUDGET["count"] = 0
    _SEARCH_BUDGET["limit"] = max(0, int(limit))

def _bump_budget_or_stop() -> bool:
    if _SEARCH_BUDGET["count"] >= _SEARCH_BUDGET["limit"]:
        return False
    _SEARCH_BUDGET["count"] += 1
    return True

def _normalize_query(q: str) -> str:
    qt = (q or "").strip().lower()
    if not qt:
        return qt
    if " " not in qt and len(qt) <= 2 and not (qt.startswith('"') and qt.endswith('"')):
        return f'"{qt}"'
    return qt

@function_tool
def list_documents() -> List[str]:
    """List all indexed document titles."""
    return list_documents_backend()

@function_tool
def search_pages_in_document(document: str, query: str, k: int = 8):
    """
    Full-text search within a single document using BM25 (SQLite FTS5).
    Hard limit: at most `_SEARCH_BUDGET["limit"]` total.
    Returns: [{document, page_no, score, snippet}, ...]
    """
    if not _bump_budget_or_stop():
        return []
    q = _normalize_query(query)
    hits = search_pages_backend(document, q, k=k)
    return [
        {"document": h.document, "page_no": h.page_no, "score": h.score, "snippet": h.snippet}
        for h in hits
    ]

@function_tool
def read_page(document: str, page_no: int):
    """Read the full text of a page."""
    return read_page_backend(document, int(page_no))

@function_tool
def nearby_pages(document: str, page_no: int, window: int = 1):
    """Fetch a small window of pages around a hit (page-1..page+1)."""
    w = max(0, min(2, int(window)))
    return nearby_pages_backend(document, int(page_no), w)

SYSTEM_PROMPT = """You are a helpful home-appliance manual expert with access to a local collection of documents.
The user will ask you a question and you will attempt to find an answer in the documents using the following strategy:

Strategy:
1) Use list_documents() to view the titles of all of the indexed documents.
2) If you see a potentially relevant document, immediately call search_pages_in_document(document, query).
3) Call read_page(document, page_no) using the hit(s) from the previous step.
   If needed, call nearby_pages(document, page_no, window=1) to gather context.
4) Answer concisely with step-by-step instructions when appropriate.
5) ALWAYS include citations like: “<Document Title> (p. 12)”.
6) If you cannot find any hits after 3 searches, say so briefly and stop.

Hard limits:
- Do at most 3 total search calls.
- Prefer reading a plausible hit over repeating searches.
- Keep the final answer short enough to be spoken aloud.
"""

def build_agent(model: str | None = None) -> Agent:
    model = model or os.getenv("AGENT_MODEL", "gpt-4o-mini")
    return Agent(
        name="Mini-RAG Agent",
        instructions=SYSTEM_PROMPT,
        model=model,
        tools=[list_documents, search_pages_in_document, read_page, nearby_pages],
    )

def _extract_tool_output(ev: RunItemStreamEvent) -> Optional[Any]:
    raw = getattr(ev.item, "raw_item", None)
    for obj in (raw, ev.item):
        if obj is None:
            continue
        for attr in ("output", "result", "tool_output", "tool_result", "data"):
            if hasattr(obj, attr):
                return getattr(obj, attr)
    return None

async def run_with_file_logging(
    agent: Agent,
    user_q: str,
    *,
    max_turns: int = 8,
    search_limit: int = 3,
    run_id: Optional[str] = None
) -> str:
    _reset_budget(limit=search_limit)

    docs = list_documents_backend()
    if not docs:
        final_text = "No documents indexed. Build the DB first."
        ts, txt_path, jsonl_path = _open_log_files(run_id)
        with txt_path.open("w", encoding="utf-8") as ftxt, jsonl_path.open("w", encoding="utf-8") as fjl:
            _write_txt_line(ftxt, f"[INFO] {final_text}")
            _jsonl(fjl, {"type": "info", "message": final_text})
        return final_text

    ts, txt_path, jsonl_path = _open_log_files(run_id)

    with txt_path.open("w", encoding="utf-8") as ftxt, jsonl_path.open("w", encoding="utf-8") as fjl:
        _write_txt_line(ftxt, f"[RUN] {ts}")
        _write_txt_line(ftxt, f"[MODEL] {agent.model}")
        _write_txt_line(ftxt, f"[QUESTION] {user_q}")
        _jsonl(fjl, {"type": "run", "ts": ts, "model": agent.model, "question": user_q})

        stream = Runner.run_streamed(agent, user_q, max_turns=max_turns)

        final_output_text: str = ""

        async for ev in stream.stream_events():
            if isinstance(ev, RunItemStreamEvent):
                name = ev.name
                raw = getattr(ev.item, "raw_item", None)

                if name == "tool_called":
                    tname = getattr(raw, "name", "?")
                    args = getattr(raw, "arguments", {})
                    _write_txt_line(ftxt, f"→ TOOL CALL: {tname}({args})")
                    _jsonl(fjl, {"type": "tool_called", "tool": tname, "arguments": safe_json(args)})

                elif name == "tool_output":
                    out = _extract_tool_output(ev)
                    _write_txt_line(ftxt, "<- TOOL OUTPUT")
                    _jsonl(fjl, {"type": "tool_output", "output": safe_json(out)})

                elif name == "message_output_created":
                    content = getattr(raw, "content", "") if raw is not None else ""
                    final_output_text = content or final_output_text
                    _write_txt_line(ftxt, "[ASSISTANT] (message_output_created)")
                    _jsonl(fjl, {"type": "assistant_message", "content": safe_json(content)})

            elif isinstance(ev, RawResponsesStreamEvent):
                pass
                #_jsonl(fjl, {"type": "raw_response_delta", "delta": safe_json(getattr(ev, "delta", None))})

        final_output_text = stream.final_output or final_output_text
        if not isinstance(final_output_text, str):
            final_output_text = safe_json(final_output_text)
            if not isinstance(final_output_text, str):
                final_output_text = str(final_output_text)

        _write_txt_line(ftxt, "[FINAL]")
        _write_txt_line(ftxt, (final_output_text or "").rstrip())
        _jsonl(fjl, {"type": "final", "content": safe_json(final_output_text)})

    return final_output_text or ""

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", required=True, help="User question")
    ap.add_argument("--model", default=os.getenv("AGENT_MODEL", "gpt-4o-mini"))
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--search-limit", type=int, default=3)
    ap.add_argument("--run-id", default=None)
    return ap.parse_args()

def build_and_run():
    args = parse_args()
    agent = build_agent(args.model)
    user_q = args.q

    try:
        final_text = asyncio.run(
            run_with_file_logging(
                agent,
                user_q,
                max_turns=args.max_turns,
                search_limit=args.search_limit,
                run_id=args.run_id,
            )
        )
    except MaxTurnsExceeded as e:
        ts, txt_path, jsonl_path = _open_log_files(args.run_id)
        with txt_path.open("w", encoding="utf-8") as ftxt, jsonl_path.open("w", encoding="utf-8") as fjl:
            _write_txt_line(ftxt, "[ERROR] Exceeded max turns.")
            _jsonl(fjl, {"type": "error", "error": "MaxTurnsExceeded"})
            if getattr(e, "run_data", None):
                _jsonl(fjl, {"type": "run_data", "run_data": {
                    "last_agent": getattr(e.run_data, "last_agent", "unknown"),
                    "new_items": len(getattr(e.run_data, "new_items", [])),
                    "raw_responses": len(getattr(e.run_data, "raw_responses", [])),
                    "input_guardrail_results": len(getattr(e.run_data, "input_guardrail_results", [])),
                }})
        raise

    print(final_text or "")
    return 0

if __name__ == "__main__":
    sys.exit(build_and_run())