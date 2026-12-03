"""Section/paragraph-aware chunking with table-preserving chunks.

Text chunks: consecutive paragraphs of one section, ~350 tokens (hard cap 480 incl. the
context header, since bge-small reads 512 tokens). A new section or heading starts a new
chunk; for PDFs a chunk is also closed at a page boundary once it has >= 120 tokens, so
most chunks cite a single page. Overlong paragraphs are split at sentence boundaries.

Table chunks: one table -> one or more chunks of whole rows; the title, units line and
column-header rows are repeated in every piece so each row keeps its column labels.

Every chunk carries document metadata copied from the manifest (via DocumentRecord) plus
locators taken from the parsed file: 1-based PDF page range and printed page labels, or
HTML page segment and printed label. No locator is invented when the file has none.
"""
from __future__ import annotations

import hashlib
import re
from typing import Callable, Optional

from .documents import DocumentRecord

TARGET_TOKENS = 350
PAGE_FLUSH_TOKENS = 120
_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z(\"'])")


def _truncate_tokens(text: str, limit: int, count_tokens: Callable[[str], int]) -> str:
    words = text.split()
    lo, hi = 0, len(words)
    while lo < hi:                      # longest word prefix within the limit
        mid = (lo + hi + 1) // 2
        if count_tokens(" ".join(words[:mid])) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return " ".join(words[:lo]) + " …"


def context_header(doc: DocumentRecord, section: Optional[str], subsection: Optional[str]) -> str:
    parts = [doc.company, doc.filing_type]
    if doc.fiscal_year:
        parts.append(f"fiscal year {doc.fiscal_year}")
    if doc.fiscal_period and doc.fiscal_period not in ("FY", str(doc.fiscal_year)):
        parts.append(doc.fiscal_period)
    if doc.period_end_date:
        parts.append(f"period ended {doc.period_end_date}")
    if section:
        parts.append(section)
    if subsection and subsection != section:
        parts.append(subsection)
    return " | ".join(parts)


def _locator(pages: list[int], labels: list[str], segs: list[int], section: Optional[str]) -> str:
    def rng(xs):
        xs = [x for x in xs if x not in (None, "")]
        if not xs:
            return None
        return str(xs[0]) if xs[0] == xs[-1] else f"{xs[0]}-{xs[-1]}"
    if pages:
        s = f"PDF page {rng(pages)}"
    else:
        s = f"HTML page segment {rng(segs)}"
    p = rng(labels)
    if p:
        s += f" (printed page {p})"
    if section:
        s += f"; {section}"
    return s


def chunk_document(doc: DocumentRecord, parsed: dict, count_tokens: Callable[[str], int],
                   max_tokens: int = 480) -> tuple[list[dict], dict]:
    chunks: list[dict] = []
    stats = {"heading_only_buffers_dropped": 0, "oversized_rows_truncated": 0}

    def make(btype: str, text: str, blocks: list[dict], extra: Optional[dict] = None):
        first = blocks[0]
        pages = [b["page_number"] for b in blocks if b.get("page_number")]
        labels = [b["printed_page_label"] for b in blocks if b.get("printed_page_label")]
        segs = [b["html_segment"] for b in blocks if b.get("html_segment")]
        header = context_header(doc, first["section"], first["subsection"])
        chunks.append({
            "chunk_id": f"{doc.document_id}::{len(chunks):05d}",
            "document_id": doc.document_id, "chunk_index": len(chunks), "chunk_type": btype,
            "dataset": doc.dataset, "company": doc.company, "ticker": doc.ticker, "cik": doc.cik,
            "filing_type": doc.filing_type, "fiscal_year": doc.fiscal_year,
            "fiscal_period": doc.fiscal_period, "period_end_date": doc.period_end_date,
            "filing_date": doc.filing_date, "accession_number": doc.accession_number,
            "section": first["section"], "subsection": first["subsection"],
            "text": text, "context_header": header,
            "source_path": doc.source_path, "source_url": doc.source_url,
            "original_doc_link": doc.original_doc_link,
            "page_start": min(pages) if pages else None, "page_end": max(pages) if pages else None,
            "printed_page_start": labels[0] if labels else None,
            "printed_page_end": labels[-1] if labels else None,
            "html_segment_start": min(segs) if segs else None,
            "html_segment_end": max(segs) if segs else None,
            "locator": _locator(sorted(set(pages)), labels, sorted(set(segs)), first["section"]),
            "n_tokens": count_tokens(header + "\n" + text),
            "content_hash": hashlib.sha1((header + "\n" + text).encode("utf-8")).hexdigest(),
            "doc_sha256": doc.sha256,
            **(extra or {}),
        })

    buf: list[dict] = []

    buf_tok = 0          # running content-token count of buf (avoids re-tokenizing the buffer)

    def ct(s: str) -> int:  # content tokens, without the 2 special tokens
        return max(0, count_tokens(s) - 2)

    def add(block: dict) -> None:
        nonlocal buf_tok
        buf.append(block)
        buf_tok += ct(block["text"])

    def flush():
        nonlocal buf, buf_tok
        if not buf:
            return
        if all(b["type"] == "heading" for b in buf):
            stats["heading_only_buffers_dropped"] += 1
        else:
            make("text", "\n".join(b["text"] for b in buf), buf)
        buf, buf_tok = [], 0

    for b in parsed["blocks"]:
        if b["type"] == "table":
            flush()
            t = b["table"]
            head_lines = [l for l in ([f"[Table] {t['title']}" if t.get("title") else "",
                                       f"(units: {t['units']})" if t.get("units") else ""] +
                                      [" | ".join(r).rstrip(" |") for r in t["header_rows"]]) if l.strip()]
            header = context_header(doc, b["section"], b["subsection"])
            # very tall multi-row headers: keep title/units and the last two header rows
            while len(head_lines) > 2 and count_tokens("\n".join(head_lines)) > 160:
                head_lines.pop(len(head_lines) - 3 if len(head_lines) > 3 else 1)
            budget = max(120, max_tokens - count_tokens(header + "\n" + "\n".join(head_lines)) - 4)
            piece, start, piece_tok = [], 0, 0
            rows = [" | ".join(r).rstrip(" |") for r in t["rows"]]
            for i, line in enumerate(rows):
                n = ct(line)
                if n > budget:   # a single enormous row: keep its beginning
                    line = _truncate_tokens(line, budget, count_tokens)
                    n = ct(line)
                    stats["oversized_rows_truncated"] += 1
                if piece and piece_tok + n > budget:
                    make("table", "\n".join(head_lines + piece), [b],
                         {"table_id": t["table_id"], "table_units": t.get("units"), "table_rows": [start, i - 1]})
                    piece, start, piece_tok = [], i, 0
                piece.append(line)
                piece_tok += n
            if piece or not rows:
                make("table", "\n".join(head_lines + piece), [b],
                     {"table_id": t["table_id"], "table_units": t.get("units"),
                      "table_rows": [start, len(rows) - 1] if rows else None})
            continue

        if buf and (b["section"] != buf[-1]["section"]):
            flush()
        if b["type"] == "heading":
            if buf and any(x["type"] != "heading" for x in buf):
                flush()
            add(b)
            continue
        # paragraph
        if buf and b.get("page_number") and buf[-1].get("page_number") \
                and b["page_number"] != buf[-1]["page_number"] and buf_tok >= PAGE_FLUSH_TOKENS:
            flush()
        n = ct(b["text"])
        if buf and buf_tok + n > TARGET_TOKENS:
            flush()
        if n <= TARGET_TOKENS:
            add(b)
            continue
        # overlong paragraph: sentence-level split (word windows for run-on "sentences")
        piece: list[str] = []
        sents: list[str] = []
        for sent in _SENT_SPLIT.split(b["text"]):
            if ct(sent) > TARGET_TOKENS:
                words = sent.split()
                # run-on text (no sentence ends, e.g. numbers): 80-word windows stay < 480 tokens
                sents.extend(" ".join(words[k:k + 80]) for k in range(0, len(words), 80))
            else:
                sents.append(sent)
        piece_tok = 0
        for sent in sents:
            n = ct(sent)
            if piece and piece_tok + n > TARGET_TOKENS:
                add({**b, "text": " ".join(piece)})
                flush()
                piece, piece_tok = [], 0
            piece.append(sent)
            piece_tok += n
        if piece:
            add({**b, "text": " ".join(piece)})
    flush()

    for i, c in enumerate(chunks):
        c["prev_chunk_id"] = chunks[i - 1]["chunk_id"] if i > 0 else None
        c["next_chunk_id"] = chunks[i + 1]["chunk_id"] if i + 1 < len(chunks) else None
    stats["chunks"] = len(chunks)
    stats["table_chunks"] = sum(c["chunk_type"] == "table" for c in chunks)
    stats["over_max_tokens"] = sum(c["n_tokens"] > max_tokens for c in chunks)
    return chunks, stats
