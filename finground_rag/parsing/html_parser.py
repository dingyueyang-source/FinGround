"""SEC EDGAR inline-XBRL HTML parser.

EDGAR HTML has no fixed page numbers, so no page number is invented. Locators kept:
  * html_segment: 1-based index of the segment between <hr/div style="page-break-..."> markers
  * printed_page_label: the short page label the filer printed right before a page break
    (e.g. "45" or "F-12"), when present in the file
  * section / subsection from the "Item N." headings and bold headings.
Hidden XBRL header data (display:none) is removed. Tables are rebuilt from the cell grid:
"$", "(" and ")" / "%" cells that EDGAR puts in separate <td>s are merged into their value,
and values are grouped by the column runs they occupy, so blanks stay in their column.
"""
from __future__ import annotations

import re
import warnings
from collections import Counter
from pathlib import Path
from typing import Iterator, Optional

from bs4 import BeautifulSoup, NavigableString, Tag, XMLParsedAsHTMLWarning

from .common import (PAGE_LABEL_RE, PART_RE, clean_text, find_units, is_header_values, is_toc_text, is_value,
                     pick_table_title, render_table, section_from_heading)

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

BLOCK_TAGS = {"p", "div", "table", "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6", "center",
              "section", "article", "blockquote", "pre"}
PAGE_BREAK_RE = re.compile(r"page-break-(?:after|before)\s*:\s*always|break-(?:after|before)\s*:\s*page", re.I)
BOLD_RE = re.compile(r"font-weight\s*:\s*(bold|[6-9]00)", re.I)


class ParseError(RuntimeError):
    pass


def _is_bold(el: Tag) -> bool:
    text = clean_text(el.get_text(" "))
    if not text:
        return False
    bold = 0
    for node in el.find_all(string=True):
        t = node.strip()
        if not t:
            continue
        p = node.parent
        while p is not None and p is not el.parent:
            if p.name in ("b", "strong") or BOLD_RE.search(p.get("style", "") or ""):
                bold += len(t)
                break
            p = p.parent
    return bold >= 0.9 * len(text.replace(" ", ""))


def _walk(el: Tag) -> Iterator[tuple]:
    """Yield ('break',), ('table', tag) and ('text', tag) in document order."""
    for child in el.children:
        if isinstance(child, NavigableString):
            continue
        if not isinstance(child, Tag):
            continue
        style = child.get("style", "") or ""
        if child.name == "hr" and PAGE_BREAK_RE.search(style):
            yield ("break",)
            continue
        before = re.search(r"page-break-before\s*:\s*always", style, re.I)
        after = re.search(r"page-break-after\s*:\s*always", style, re.I)
        if before:
            yield ("break",)
        if child.name == "table":
            yield ("table", child)
        elif child.name in BLOCK_TAGS and child.find(BLOCK_TAGS) is None:
            yield ("text", child)
        else:
            yield from _walk(child)
        if after:
            yield ("break",)


def _cell_text(td: Tag) -> str:
    t = clean_text(td.get_text(" "))
    t = re.sub(r"\(\s+", "(", t)
    t = re.sub(r"\s+\)", ")", t)
    t = re.sub(r"\$\s+(?=[\d(])", "$", t)
    return re.sub(r"(?<=\d)\s+%", "%", t)


def _table_grid(table: Tag) -> list[list[tuple[int, int, str]]]:
    grid = []
    for tr in table.find_all("tr"):
        col, cells = 0, []
        for td in tr.find_all(["td", "th"], recursive=False):
            try:
                span = max(1, int(td.get("colspan", 1)))
            except ValueError:
                span = 1
            t = _cell_text(td)
            if t:
                cells.append((col, col + span - 1, t))
            col += span
        grid.append(cells)
    return grid


def _convert_table(table: Tag) -> Optional[dict]:
    grid = [r for r in _table_grid(table) if r]
    if not grid:
        return None
    # merge "$" / "(" with the next cell and ")" / "%" with the previous one
    merged_grid = []
    for cells in grid:
        out: list[list] = []
        for c0, c1, t in cells:
            if out and out[-1][2] in ("$", "(", "($", "€", "£") and (is_value(out[-1][2] + t) or t[:1].isdigit()):
                out[-1] = [out[-1][0], c1, out[-1][2] + t]
            elif out and t in (")", "%", ")%", "pts", "bps", "x") and out[-1][2][-1:].isdigit():
                out[-1] = [out[-1][0], c1, out[-1][2] + t]
            else:
                out.append([c0, c1, t])
        merged_grid.append(out)
    has_values = any(is_value(t) for cells in merged_grid for (_, _, t) in cells[1:])
    n_cols_used = max(len(c) for c in merged_grid)
    if not has_values and n_cols_used <= 2:
        return {"layout_text": "\n".join(" ".join(t for _, _, t in cells) for cells in merged_grid)}
    # Value columns = grid columns covered by value cells (after "$"/")" merging) that are
    # not the row label. Runs of adjacent value columns form one output column; everything
    # left of the first value column is the row label.
    # intervals of grid columns covered by value cells; overlapping intervals = same column
    spans = sorted({(c0, c1) for cells in merged_grid for k, (c0, c1, t) in enumerate(cells)
                    if k > 0 and is_value(t)})
    if not spans:
        return {"layout_text": "\n".join(" ".join(t for _, _, t in cells) for cells in merged_grid)}
    merged_spans: list[list[int]] = []
    for c0, c1 in spans:
        if merged_spans and c0 <= merged_spans[-1][1]:
            merged_spans[-1][1] = max(merged_spans[-1][1], c1)
        else:
            merged_spans.append([c0, c1])
    groups = [list(range(a, b + 1)) for a, b in merged_spans]
    first_val = groups[0][0]
    rows = []
    for cells in merged_grid:
        label, line = [], [""] * len(groups)
        for c0, c1, t in cells:
            if c1 < first_val:
                label.append(t)
                continue
            # right-aligned values / centred headers: pick the group containing the cell's last
            # column, else the nearest group starting at or before it
            j = next((k for k, g in enumerate(groups) if g[0] <= c1 <= g[-1]), None)
            if j is None:
                j = max([k for k, g in enumerate(groups) if g[0] <= c1] or [0])
            line[j] = (line[j] + " " + t).strip()
        rows.append([" ".join(label)] + line)
    keep = [0] + [k for k in range(1, len(groups) + 1) if any(r[k] for r in rows)]
    rows = [[r[k] for k in keep] for r in rows]
    first_value = next((i for i, r in enumerate(rows)
                        if any(is_value(x) for x in r[1:]) and not is_header_values(r[1:])), len(rows))
    return {"header_rows": rows[:first_value], "rows": rows[first_value:], "n_cols": len(keep)}


def _is_toc_table(conv: dict) -> bool:
    rows = conv.get("header_rows", []) + conv.get("rows", [])
    hits = sum(1 for r in rows if r and re.fullmatch(r"\d{1,3}", r[-1] or "") and
               re.search(r"(?i)item\s*\d|part\s+i|note\s+\d|[A-Za-z]{4}", " ".join(r[:-1])))
    return hits >= 5 and hits >= 0.5 * len(rows)


def parse_html(path: Path) -> dict:
    try:
        raw = Path(path).read_bytes()
    except OSError as e:
        raise ParseError(f"cannot read HTML: {e}") from e
    with warnings.catch_warnings():            # EDGAR iXBRL is XHTML; lxml's HTML parser is intended
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(raw, "lxml")
    body = soup.body
    if body is None:
        raise ParseError("no <body> element")
    for el in body.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        el.decompose()                                   # hidden ix:header XBRL facts

    items: list[dict] = []                               # provisional blocks
    seg = 1
    for ev in _walk(body):
        if ev[0] == "break":
            seg += 1
            continue
        el = ev[1]
        if ev[0] == "table":
            conv = _convert_table(el)
            if conv is None:
                continue
            if "layout_text" in conv:
                t = clean_text(conv["layout_text"].replace("\n", " "))
                if t:
                    items.append({"kind": "text", "text": t, "bold": False, "seg": seg})
                continue
            items.append({"kind": "table", "conv": conv, "seg": seg})
        else:
            t = clean_text(el.get_text(" "))
            if t:
                items.append({"kind": "text", "text": t, "bold": len(t) <= 200 and _is_bold(el), "seg": seg})

    n_segments = seg
    # printed page label = short label-like text that ends a segment
    labels: dict[int, str] = {}
    last_in_seg: dict[int, int] = {}
    first_in_seg: dict[int, list[int]] = {}
    for i, it in enumerate(items):
        last_in_seg[it["seg"]] = i
        first_in_seg.setdefault(it["seg"], []).append(i)
    drop = set()
    for s, i in last_in_seg.items():
        it = items[i]
        if it["kind"] == "text" and len(it["text"]) <= 12 and PAGE_LABEL_RE.match(it["text"]):
            labels[s] = re.sub(r"(?i)^page\s+", "", it["text"])
            drop.add(i)
    # repeated running headers/footers (first two / last two short items of each segment)
    edge_counts: Counter = Counter()
    edge_items: dict[int, str] = {}
    for s, idxs in first_in_seg.items():
        for i in idxs[:2] + idxs[-2:]:
            it = items[i]
            if it["kind"] == "text" and len(it["text"]) <= 80 and i not in drop:
                key = re.sub(r"\d+", "#", it["text"].lower())
                edge_items[i] = key
    for key in set(edge_items.values()):
        edge_counts[key] = len({items[i]["seg"] for i, k in edge_items.items() if k == key})
    boiler = {k for k, n in edge_counts.items() if n >= max(3, 0.3 * n_segments)}
    drop |= {i for i, k in edge_items.items() if k in boiler}

    blocks, stats, warns = [], Counter(), []
    section: Optional[str] = None
    subsection: Optional[str] = None
    table_seq = 0
    for i, it in enumerate(items):
        if i in drop:
            stats["header_footer_items_removed"] += 1
            continue
        base = {"page_number": None, "printed_page_label": labels.get(it["seg"]), "html_segment": it["seg"]}
        if it["kind"] == "table":
            conv = it["conv"]
            if _is_toc_table(conv):
                stats["toc_tables_skipped"] += 1
                continue
            prev = " ".join(b["text"] for b in blocks[-2:])
            units = find_units(" ".join(" ".join(r) for r in conv["header_rows"]), prev)
            table_seq += 1
            title = pick_table_title([b for b in blocks[-2:] if b["html_segment"] == it["seg"]], None)
            blocks.append({"type": "table", "section": section, "subsection": subsection,
                           "text": render_table(title, units, conv["header_rows"], conv["rows"]),
                           "table": {"table_id": f"t{table_seq:04d}", "title": title, "units": units,
                                     "header_rows": conv["header_rows"], "rows": conv["rows"],
                                     "n_cols": conv["n_cols"]}, **base})
            stats["tables"] += 1
            continue
        t = it["text"]
        if is_toc_text(t):
            stats["toc_fragments_dropped"] += 1
            continue
        sec = section_from_heading(t)
        if sec:
            section, subsection = sec, None
            blocks.append({"type": "heading", "text": t, "section": section, "subsection": None, **base})
            stats["headings"] += 1
        elif PART_RE.match(t) and len(t) <= 80:
            subsection = None
            blocks.append({"type": "heading", "text": t, "section": section, "subsection": None, **base})
        elif it["bold"] and len(t) <= 150 and not t.endswith("."):
            subsection = t
            blocks.append({"type": "heading", "text": t, "section": section, "subsection": t, **base})
            stats["headings"] += 1
        else:
            blocks.append({"type": "paragraph", "text": t, "section": section, "subsection": subsection, **base})
    stats["html_segments"] = n_segments
    stats["segments_with_printed_label"] = len(labels)
    stats["blocks"] = len(blocks)
    if not blocks:
        raise ParseError("no text extracted from HTML")
    if section is None:
        warns.append("no 'Item N.' section headings found")
    return {"blocks": blocks, "stats": dict(stats), "warnings": warns}
