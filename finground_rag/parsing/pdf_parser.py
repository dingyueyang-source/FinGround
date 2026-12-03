"""PDF filing parser built on PyMuPDF.

Why PyMuPDF instead of Docling (used by RAG-Challenge-2 / RAG-cy): on this CPU-only
machine Docling took 3.3 s/page (12,013 FinanceBench pages ~ 11 h), while PyMuPDF reads
span geometry in ~2 ms/page. Financial statements in SEC-style PDFs are whitespace-aligned
tables, so rows and columns can be rebuilt from span coordinates:

1. spans -> rows: spans whose vertical centres coincide form one visual row;
   inside a row a horizontal gap larger than the font size starts a new cell.
2. headers/footers: rows in the top/bottom page bands that repeat (digits ignored) on
   many pages are removed; the printed page label is read from the bottom band and kept
   separately from the 1-based physical page number.
3. table-of-contents / index pages (many "title ... page-number" rows) are skipped.
4. table regions: runs of rows with numeric cells to the right of a label. Column anchors
   come from clustering the right edges of numeric cells, so every value is placed under
   its year/column even when a cell is blank.
5. headings (bold or larger font, short) update the section ("Item 7. ...") / subsection.

Encrypted PDFs: PyMuPDF opens owner-password (permission-only) PDFs, including AES ones,
without a password. A PDF that really needs a user password is reported as an error.
"""
from __future__ import annotations

import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pymupdf

from .common import (PAGE_LABEL_RE, PART_RE, YEAR_RE, clean_text, find_units, is_header_values,
                     is_toc_line, is_toc_text, is_value, pick_table_title, render_table,
                     section_from_heading)

TOP_BAND, BOTTOM_BAND = 0.075, 0.915
_TEXT_FLAGS = (pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_MEDIABOX_CLIP) & ~pymupdf.TEXT_PRESERVE_LIGATURES


class ParseError(RuntimeError):
    pass


@dataclass
class Cell:
    x0: float
    x1: float
    text: str


@dataclass
class Row:
    y0: float
    y1: float
    size: float
    bold: bool
    cells: list[Cell] = field(default_factory=list)

    @property
    def text(self) -> str:
        return clean_text(" ".join(c.text for c in self.cells))

    def value_cells(self) -> list[Cell]:
        return [c for c in self.cells[1:] if is_value(c.text)] if len(self.cells) > 1 else []


def _page_rows(page) -> list[Row]:
    spans = []
    for b in page.get_text("dict", flags=_TEXT_FLAGS)["blocks"]:
        for line in b.get("lines", []):
            if abs(line["dir"][1]) > 0.1:          # skip rotated text (side margins)
                continue
            for s in line["spans"]:
                t = clean_text(s["text"])
                if t:
                    x0, y0, x1, y1 = s["bbox"]
                    spans.append((x0, y0, x1, y1, t, s["size"], bool(s["flags"] & 16)))
    spans.sort(key=lambda s: ((s[1] + s[3]) / 2, s[0]))
    rows: list[list] = []
    for sp in spans:
        yc = (sp[1] + sp[3]) / 2
        if rows:
            r = rows[-1]
            ryc = sum((x[1] + x[3]) / 2 for x in r) / len(r)
            if abs(yc - ryc) <= 0.5 * min(sp[5], r[0][5]):
                r.append(sp)
                continue
        rows.append([sp])
    out = []
    for r in rows:
        r.sort(key=lambda s: s[0])
        size = statistics.median(s[5] for s in r)
        row = Row(y0=min(s[1] for s in r), y1=max(s[3] for s in r), size=size,
                  bold=all(s[6] for s in r))
        prev_bold = None
        for s in r:
            gap_limit = max(1.0 * s[5], 5.0)
            if row.cells and s[0] - row.cells[-1].x1 <= gap_limit:
                prev = row.cells[-1]
                # touching spans of the same style are one word (kerning splits); a bold/regular
                # switch ("Operating Activities" + "Net cash ...") is a word boundary
                sep = "" if s[0] - prev.x1 < 0.15 * s[5] and s[6] == prev_bold else " "
                prev.text, prev.x1 = prev.text + sep + s[4], s[2]
            else:
                row.cells.append(Cell(s[0], s[2], s[4]))
            prev_bold = s[6]
        # "$" or "(" alone belongs to the next cell; ")" or "%" alone to the previous one
        merged: list[Cell] = []
        for c in row.cells:
            if merged and merged[-1].text in ("$", "(", "($") and is_value(merged[-1].text + c.text.replace(" ", "")):
                merged[-1] = Cell(merged[-1].x0, c.x1, merged[-1].text + c.text)
            elif merged and c.text in (")", "%", ")%") and is_value(merged[-1].text + c.text):
                merged[-1] = Cell(merged[-1].x0, c.x1, merged[-1].text + c.text)
            else:
                merged.append(c)
        row.cells = merged
        out.append(row)
    return out


def _band_key(text: str) -> str:
    return re.sub(r"\d+", "#", text.lower()).strip()


def _is_toc_page(rows: list[Row]) -> bool:
    hits = 0
    for r in rows:
        if len(r.cells) >= 2 and re.fullmatch(r"\d{1,3}", r.cells[-1].text) \
                and re.search(r"[A-Za-z]{3}", r.cells[0].text) and not r.value_cells()[:-1]:
            hits += 1
        elif re.match(r"^(item\s*\d{1,2}[abc]?\.?)\s+.*\s\d{1,3}$", r.text, re.I) or is_toc_line(r.text):
            hits += 1
    return hits >= 6 and hits >= 0.4 * max(1, len(rows))


def _is_table_row(r: Row, page_width: float) -> bool:
    vals = r.value_cells()
    return bool(vals) and vals[0].x0 > 0.35 * page_width


def _is_header_row(r: Row, page_width: float) -> bool:
    if len(r.cells) < 2 or len(r.text) > 160:
        return False
    tail = r.cells[1:] if r.cells[0].x0 < 0.3 * page_width else r.cells
    return all(len(c.text) <= 40 for c in tail) and any(
        YEAR_RE.match(t) for c in tail for t in c.text.replace(",", " ").split()) or \
        (all(c.x0 > 0.3 * page_width for c in r.cells) and all(len(c.text) <= 40 for c in r.cells))


def _anchors(rows: list[Row]) -> list[float]:
    xs = sorted(c.x1 for r in rows for c in r.value_cells())
    groups: list[list[float]] = []
    for x in xs:
        if groups and x - groups[-1][-1] <= 12:
            groups[-1].append(x)
        else:
            groups.append([x])
    min_support = max(1, int(0.15 * len(rows)))
    return [sum(g) / len(g) for g in groups if len(g) >= min_support]


def _layout_table(rows: list[Row], page_width: float) -> tuple[list[list[str]], list[list[str]]]:
    """Return (header_rows, body_rows) aligned to numeric column anchors."""
    anchors = _anchors([r for r in rows if _is_table_row(r, page_width)])
    if not anchors:
        return [], [[r.text] for r in rows]
    first = anchors[0]
    header, body, seen_value = [], [], False
    for r in rows:
        label_parts, cols = [], [""] * len(anchors)
        for c in r.cells:
            centre = (c.x0 + c.x1) / 2
            if c.x1 < first - 30 and not (is_value(c.text) and c is not r.cells[0]):
                label_parts.append(c.text)
                continue
            # values align on their right edge; column headers are often centred
            j = min(range(len(anchors)), key=lambda k: min(abs(anchors[k] - c.x1), abs(anchors[k] - centre)))
            cols[j] = (cols[j] + " " + c.text).strip()
        line = [" ".join(label_parts)] + cols
        if _is_table_row(r, page_width) and not is_header_values([c.text for c in r.value_cells()]):
            seen_value = True
        (body if seen_value else header).append(line)
    return header, body


def parse_pdf(path: Path) -> dict:
    try:
        doc = pymupdf.open(str(path))
    except Exception as e:  # corrupt / unreadable file
        raise ParseError(f"cannot open PDF: {e}") from e
    if doc.needs_pass:
        raise ParseError("PDF requires a user password; cannot be read")
    warnings: list[str] = []
    pages = []
    for page in doc:
        try:
            pages.append((page.number + 1, page.rect.width, page.rect.height, _page_rows(page)))
        except Exception as e:
            warnings.append(f"page {page.number + 1}: text extraction failed: {e}")
            pages.append((page.number + 1, page.rect.width, page.rect.height, []))
    n_pages = len(pages)
    if n_pages == 0:
        raise ParseError("PDF has no pages")

    # header / footer bands repeated across pages
    band_counts: Counter = Counter()
    for _, _, h, rows in pages:
        keys = {_band_key(r.text) for r in rows if r.y1 < TOP_BAND * h or r.y0 > BOTTOM_BAND * h}
        band_counts.update(keys)
    boiler = {k for k, n in band_counts.items() if n >= max(3, 0.3 * n_pages)}

    # body font size = most frequent size (by characters) among long prose-like rows;
    # tables use smaller fonts and must not pull this value down
    size_chars: Counter = Counter()
    for _, _, _, rows in pages:
        for r in rows:
            if len(r.text) >= 60 and len(r.cells) <= 2:
                size_chars[round(r.size, 1)] += len(r.text)
    body_size = size_chars.most_common(1)[0][0] if size_chars else 10.0

    blocks: list[dict] = []
    section: Optional[str] = None
    subsection: Optional[str] = None
    stats = Counter()
    table_seq = 0
    for pno, width, height, rows in pages:
        label = None
        kept: list[Row] = []
        for r in rows:
            in_band = r.y1 < TOP_BAND * height or r.y0 > BOTTOM_BAND * height
            if in_band and r.y0 > BOTTOM_BAND * height:
                cand = r.cells[-1].text if r.cells else ""
                if PAGE_LABEL_RE.match(cand):
                    label = re.sub(r"(?i)^page\s+", "", cand)
            # a lone page label as the last line of the page, wherever the text ends
            # (EDGAR-printed PDFs put "11" right under the last paragraph, ~60% down)
            if not in_band and r is rows[-1] and len(r.cells) == 1 and len(r.text) <= 8 \
                    and PAGE_LABEL_RE.match(r.text):
                label = re.sub(r"(?i)^page\s+", "", r.text)
                stats["header_footer_rows_removed"] += 1
                continue
            if in_band and (_band_key(r.text) in boiler or PAGE_LABEL_RE.match(r.text)):
                stats["header_footer_rows_removed"] += 1
                continue
            kept.append(r)
        if not kept:
            stats["empty_pages"] += 1
            continue
        if _is_toc_page(kept):
            # An index page can still open a new item ("Item 8. Financial Statements ..."
            # followed by the list of statements); keep that section change.
            for r in kept:
                sec = section_from_heading(r.text)
                if sec and r.bold and not re.search(r"\s\d{1,3}$", r.text):
                    section, subsection = sec, None
            stats["toc_pages_skipped"] += 1
            continue
        stats["pages_with_text"] += 1

        def emit(btype: str, text: str, **extra):
            if btype == "paragraph" and is_toc_text(text):
                stats["toc_fragments_dropped"] += 1
                return
            blocks.append({"type": btype, "text": text, "section": section, "subsection": subsection,
                           "page_number": pno, "printed_page_label": label, "html_segment": None, **extra})

        i, para, last_y = 0, [], None
        while i < len(kept):
            r = kept[i]
            # table start: a numeric row, or a header row followed by a numeric row
            if _is_table_row(r, width) or (_is_header_row(r, width) and any(
                    _is_table_row(x, width) for x in kept[i + 1:i + 4])):
                j, misses = i, 0
                while j < len(kept):
                    x = kept[j]
                    if _is_table_row(x, width) or _is_header_row(x, width):
                        misses = 0
                    elif len(x.text) <= 110 and any(_is_table_row(y, width) for y in kept[j + 1:j + 4]):
                        misses += 1
                    else:
                        break
                    j += 1
                region = kept[i:j]
                if sum(_is_table_row(x, width) for x in region) >= 2:
                    if para:
                        emit("paragraph", clean_text(" ".join(para)))
                        para = []
                    header, body = _layout_table(region, width)
                    prev_text = " ".join(b["text"] for b in blocks[-3:] if b["page_number"] == pno)
                    units = find_units(" ".join(" ".join(h) for h in header), prev_text)
                    table_seq += 1
                    title = pick_table_title([b for b in blocks[-2:] if b["page_number"] == pno], None)
                    emit("table", render_table(title, units, header, body), table={
                        "table_id": f"t{table_seq:04d}", "title": title, "units": units,
                        "header_rows": header, "rows": body, "n_cols": max(len(x) for x in header + body)})
                    stats["tables"] += 1
                    i, last_y = j, region[-1].y1
                    continue
            text = r.text
            heading = (len(text) <= 150 and not text.endswith((".", ",", ";")) and len(r.cells) <= 2
                       and (r.bold or r.size >= body_size + 1.5) and re.search(r"[A-Za-z]{3}", text)) \
                or section_from_heading(text) is not None and len(text) <= 150 and (r.bold or r.size >= body_size)
            if heading:
                if para:
                    emit("paragraph", clean_text(" ".join(para)))
                    para = []
                sec = section_from_heading(text)
                if sec:
                    section, subsection = sec, None
                elif PART_RE.match(text):
                    subsection = None
                else:
                    subsection = text
                emit("heading", text)
                stats["headings"] += 1
            else:
                gap = (r.y0 - last_y) if last_y is not None else 0
                if para and gap > 0.9 * r.size:
                    emit("paragraph", clean_text(" ".join(para)))
                    para = []
                # re-join words hyphenated across lines
                if para and para[-1].endswith("-") and text[:1].islower():
                    para[-1] = para[-1][:-1] + text
                else:
                    para.append(text)
            last_y = r.y1
            i += 1
        if para:
            emit("paragraph", clean_text(" ".join(para)))

    stats["pages"] = n_pages
    stats["blocks"] = len(blocks)
    if stats["pages_with_text"] == 0:
        raise ParseError("no extractable text (scanned PDF? OCR is not enabled)")
    if stats["pages_with_text"] < 0.5 * n_pages:
        warnings.append(f"only {stats['pages_with_text']} of {n_pages} pages have extractable text")
    return {"blocks": blocks, "stats": dict(stats), "warnings": warnings,
            "encrypted": bool(doc.is_encrypted or doc.metadata.get("encryption")),
            "pdf_page_count": n_pages}
