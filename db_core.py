from __future__ import annotations

import json
import sqlite3
import sys
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_PATH = Path("db/docs.db")
MARKER_OUT = Path("marker_out")

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS documents(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  title TEXT UNIQUE NOT NULL
);
CREATE TABLE IF NOT EXISTS pages(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  page_no INTEGER NOT NULL,
  text TEXT NOT NULL,
  low_text INTEGER DEFAULT 0,
  toc_section TEXT,
  checksum TEXT,
  UNIQUE(document_id, page_no)
);
CREATE VIRTUAL TABLE IF NOT EXISTS pages_fts
USING fts5(document_id UNINDEXED, page_no UNINDEXED, text);
"""

def html_to_text(h): 
    h = h.replace("<br>", "\n").replace("<br/>","\n").replace("<br />","\n")
    return re.sub(r"<[^>]+>","",h).strip()

def extract_from_marker_json(in_path: Path) -> dict:
    raw = json.loads(in_path.read_text())
    title = (raw.get("title") or in_path.stem).strip()
    pages = []
    n = 0
    for node in raw.get("children", []):
        if node.get("block_type") != "Page": 
            continue
        n += 1
        chunks, toc, has_images = [], None, False
        for blk in (node.get("children") or []):
            bt = blk.get("block_type")
            if bt in ("Text","SectionHeader","Caption","TableCell","TableOfContents"):
                if (h := blk.get("html")): 
                    chunks.append(html_to_text(h))
                if bt == "SectionHeader" and not toc:
                    toc = html_to_text(blk.get("html",""))
            elif bt in ("Picture","PictureGroup"):
                has_images = True
        pages.append({"page_no": n, "text": "\n".join(chunks).strip(),
                      "low_text": False, "toc_section": toc,
                      "has_images": has_images, "checksum": None})
    return {"title": title, "pages": pages}

def connect_db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys=ON;")
    return con

def ensure_schema(con: sqlite3.Connection) -> None:
    for stmt in [s for s in SCHEMA.split(";") if s.strip()]:
        con.execute(stmt)
    con.commit()

def get_or_create_doc(con: sqlite3.Connection, title: str) -> int:
    row = con.execute("SELECT id FROM documents WHERE title=?", (title,)).fetchone()
    if row:
        return row[0]
    cur = con.execute("INSERT INTO documents(title) VALUES(?)", (title,))
    con.commit()
    return cur.lastrowid

def upsert_page(
    con: sqlite3.Connection,
    doc_id: int,
    page_no: int,
    text: str,
    low_text: int = 0,
    toc_section: Optional[str] = None,
    checksum: Optional[str] = None,
) -> None:
    con.execute(
        """
        INSERT INTO pages(document_id, page_no, text, low_text, toc_section, checksum)
        VALUES(?,?,?,?,?,?)
        ON CONFLICT(document_id, page_no) DO UPDATE SET
          text=excluded.text,
          low_text=excluded.low_text,
          toc_section=excluded.toc_section,
          checksum=excluded.checksum
        """,
        (doc_id, page_no, text, low_text, toc_section, checksum),
    )
    con.execute("DELETE FROM pages_fts WHERE document_id=? AND page_no=?", (doc_id, page_no))
    con.execute(
        "INSERT INTO pages_fts(document_id, page_no, text) VALUES(?,?,?)",
        (doc_id, page_no, text),
    )

def index_marker_dir(source_dir: Path) -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()
        
    con = connect_db()
    ensure_schema(con)
    files = sorted(source_dir.rglob("**/*.json"))
    files = [f for f in files if not f.match("**_meta.json")]
    if not files:
        print(f"No valid JSON files in {source_dir}", file=sys.stderr)
        return
    t0 = time.time()
    total_pages = 0
    for jf in files:
        try:
            _ = json.loads(jf.read_text())
        except Exception as e:
            print(f"Skip {jf.name}: {e}", file=sys.stderr)
            continue
        data = extract_from_marker_json(jf)
        title = data.get("title") or jf.stem
        pages = data.get("pages") or []
        doc_id = get_or_create_doc(con, title)
        for i, pg in enumerate(pages, start=1):
            text = (pg.get("text") or "").strip()
            low = int(pg.get("low_text") or (len(text) < 120))
            upsert_page(con, doc_id, i, text, low, pg.get("toc_section"), pg.get("checksum"))
        con.commit()
        total_pages += len(pages)
        print(f"Indexed {len(pages):4d} pages from {jf.name} as '{title}' (doc_id={doc_id})")
    dt = time.time() - t0
    print(f"Done. {total_pages} pages in {dt:.2f}s")

@dataclass
class Hit:
    document: str
    page_no: int
    score: float
    snippet: str

def list_documents_backend() -> List[str]:
    con = connect_db(); ensure_schema(con)
    rows = con.execute("SELECT title FROM documents ORDER BY title").fetchall()
    return [r[0] for r in rows]

def search_documents_backend(query: str, k: int = 20) -> List[Hit]:
    con = connect_db(); ensure_schema(con)
    sql = """
    SELECT d.title,
           f.page_no,
           bm25(pages_fts) AS score,
           snippet(pages_fts, 2, '', '', ' … ', 8) AS snip
    FROM pages_fts AS f
    JOIN documents d ON d.id = f.document_id
    WHERE pages_fts MATCH ?
    ORDER BY score
    LIMIT ?;
    """
    hits: List[Hit] = []
    for title, page_no, score, snip in con.execute(sql, (query, k)).fetchall():
        hits.append(Hit(title, page_no, float(score), snip or ""))
    return hits

def search_pages_backend(document: str, query: str, k: int = 8) -> List[Hit]:
    con = connect_db(); ensure_schema(con)
    row = con.execute("SELECT id FROM documents WHERE title=?", (document,)).fetchone()
    if not row:
        return []
    doc_id = row[0]
    sql = """
    SELECT d.title,
           f.page_no,
           bm25(pages_fts) AS score,
           snippet(pages_fts, 2, '', '', ' … ', 8) AS snip
    FROM pages_fts AS f
    JOIN documents d ON d.id = f.document_id
    WHERE f.document_id = ? AND pages_fts MATCH ?
    ORDER BY score
    LIMIT ?;
    """
    hits: List[Hit] = []
    for title, page_no, score, snip in con.execute(sql, (doc_id, query, k)).fetchall():
        hits.append(Hit(title, page_no, float(score), snip or ""))
    return hits

def read_page_backend(document: str, page_no: int) -> Dict[str, Any]:
    con = connect_db(); ensure_schema(con)
    row = con.execute("""
        SELECT p.text, p.toc_section, p.low_text
        FROM pages p JOIN documents d ON d.id=p.document_id
        WHERE d.title=? AND p.page_no=?;
    """, (document, page_no)).fetchone()
    if not row:
        return {}
    text, toc, low = row
    return {
        "document": document,
        "page_no": page_no,
        "toc_section": toc,
        "low_text": bool(low),
        "text": text,
    }

def nearby_pages_backend(document: str, page_no: int, window: int = 1):
    out = []
    for p in range(max(1, page_no - window), page_no + window + 1):
        rec = read_page_backend(document, p)
        if rec:
            out.append(rec)
    return out

if __name__ == "__main__":
    src = MARKER_OUT.expanduser().resolve()
    if not src.exists() or not src.is_dir():
        print(f"Error: directory not found: {src}", file=sys.stderr)
        sys.exit(1)

    index_marker_dir(src)