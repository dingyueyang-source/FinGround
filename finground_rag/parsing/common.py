"""Shared helpers and the parsed-document schema used by the PDF and HTML parsers.

Parsed document (JSON):
{
  "document_id", "parser", "parser_version", "source_path", "source_sha256",
  "blocks": [Block...],              # in reading order, TOC / headers / footers removed
  "stats": {...}, "warnings": [...]
}
Block:
  type            "heading" | "paragraph" | "table"
  text            plain text; for tables one line per row, cells joined by " | "
  section         latest 10-K/10-Q item heading, e.g. "Item 8. Financial Statements ..." (or None)
  subsection      latest heading-like line inside the section (or None)
  page_number     PDF: 1-based physical page index in the file (NOT the printed page number)
  printed_page_label  page label printed on that page (PDF footer / HTML text before a page break), or None
  html_segment    HTML: 1-based index of the page-break segment (None for PDF)
  table           tables only: {"title", "units", "header_rows", "rows", "n_cols"}
"""
from __future__ import annotations

import re
from typing import Optional

# One value cell of a financial table: 1,234 | (1,234) | $ 1,234 | -12.5% | — | 2023
VALUE_RE = re.compile(r"^[\(\-–—]?\s*\$?\s*\(?[\-–]?\d[\d,]*(\.\d+)?\s*\)?\s*%?\)?$|^[—–\-]{1,2}$|^n/?m$|^nm$", re.I)
YEAR_RE = re.compile(r"^(19|20)\d{2}$")
ITEM_RE = re.compile(r"^item\s*(\d{1,2}[abc]?)\s*[\.\:\-–—]?\s*(.*)$", re.I)
PART_RE = re.compile(r"^part\s+(i{1,3}|iv)\b\.?\s*(.*)$", re.I)
PAGE_LABEL_RE = re.compile(r"^(?:page\s+)?([a-z]{0,2}-?\s?\d{1,4}|[ivxlc]{1,6})$", re.I)
UNITS_RE = re.compile(
    r"\((?:[^()]*?)\b(?:in|dollars in|amounts in|\$ in|usd in)\s+(?:millions|thousands|billions)[^()]*\)"
    r"|\((?:millions|thousands|billions)(?:[^()]*)\)"
    r"|\b(?:in|dollars in|amounts in)\s+(?:millions|thousands|billions)(?:\s+of\s+(?:u\.s\.\s+)?dollars)?"
    r"(?:,?\s+except\s+(?:per[\s-]share|share|percentages?)[^.;\n)]*)?", re.I)


_DOT_LEADER = re.compile(r"(?:\s?\.){4,}|(?:\s?…){2,}|_{4,}")


def clean_text(s: str) -> str:
    s = s.replace(" ", " ").replace("​", "").replace("﻿", "")
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = _DOT_LEADER.sub(" … ", s)          # "Trust ........ 6" -> "Trust … 6"
    return re.sub(r"[ \t]+", " ", s).strip()


def is_toc_line(text: str) -> bool:
    """'Item 7. Management's Discussion … 25' / '2.35 Trust … 6' style index lines."""
    return bool(re.search(r"…\s*[A-Z]?-?\d{1,3}$", text))


def is_toc_text(text: str) -> bool:
    """A block that is mostly a table of contents (3+ dot-leader page references)."""
    return len(re.findall(r"…\s*[A-Z]?-?\d{1,3}\b", text)) >= 3


def is_value(cell: str) -> bool:
    return bool(VALUE_RE.match(cell.strip()))


DATE_HEADER_RE = re.compile(
    r"^((19|20)\d{2}|(fiscal|fy)\s*(19|20)\d{2}|q[1-4]\s*(19|20)\d{2}|"
    r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+(19|20)\d{2})$", re.I)


def is_header_values(values: list[str]) -> bool:
    """True when all non-empty 'value' cells of a row are years/dates (a column-header row)."""
    vals = [v.strip() for v in values if v and v.strip()]
    return bool(vals) and all(DATE_HEADER_RE.match(v) or all(YEAR_RE.match(t) for t in v.split()) for v in vals)


def pick_table_title(prev_blocks: list[dict], subsection: Optional[str]) -> Optional[str]:
    """Nearest short title-like block right before the table, else the current subsection."""
    for b in reversed(prev_blocks[-2:]):
        t = b["text"].strip()
        if b["type"] in ("heading", "paragraph") and 3 <= len(t) <= 150 and not t.endswith((".", ":", ";")) \
                and not UNITS_RE.fullmatch(t.strip("() ")) and not t.startswith("/s/"):
            return t
    return subsection


def find_units(*texts: str) -> Optional[str]:
    for t in texts:
        if not t:
            continue
        m = UNITS_RE.search(t)
        if m:
            return m.group(0).strip()
    return None


def section_from_heading(text: str) -> Optional[str]:
    """'Item 7. Management's Discussion ...' -> normalized item heading, else None."""
    t = text.strip()
    if len(t) > 160:
        return None
    m = ITEM_RE.match(t)
    if not m:
        return None
    rest = m.group(2).strip(" .:-–—")
    return f"Item {m.group(1).upper()}." + (f" {rest}" if rest else "")


def render_table(title: Optional[str], units: Optional[str], header_rows: list[list[str]],
                 rows: list[list[str]]) -> str:
    lines = []
    if title:
        lines.append(f"[Table] {title}")
    if units:
        lines.append(f"(units: {units})")
    for r in header_rows + rows:
        lines.append(" | ".join(c for c in r).rstrip(" |"))
    return "\n".join(l for l in lines if l.strip())
