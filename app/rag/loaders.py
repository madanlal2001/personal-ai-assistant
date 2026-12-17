"""
DocumentLoader implementations: turn a file into LoadedSection(s) of
plain text ready for chunking.

TXT/MD/CSV/JSON are all read as a single unpaginated section. CSV and
JSON are deliberately NOT parsed into structured row/field
representations here -- RAG's job is semantic search over document
text, not structured querying (that's FileTool's job, see
app/tools/builtin/file_tool.py). JSON is pretty-printed
(json.dumps(..., indent=2)) rather than embedded minified, which reads
better for both a human and the embedding model; CSV is embedded as its
raw text.

PDFLoader is the one loader that produces multiple sections (one per
page), via pypdf -- a real page number for each chunk, never fabricated
(a page with no extractable text simply contributes no section, rather
than an empty one with a guessed number).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from app.rag.base import DocumentLoader, LoadedSection


class TextLoader(DocumentLoader):
    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".txt"

    def load(self, path: Path) -> list[LoadedSection]:
        text = path.read_text(encoding="utf-8")
        return [LoadedSection(text=text)] if text.strip() else []


class MarkdownLoader(DocumentLoader):
    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".md"

    def load(self, path: Path) -> list[LoadedSection]:
        text = path.read_text(encoding="utf-8")
        return [LoadedSection(text=text)] if text.strip() else []


class CSVLoader(DocumentLoader):
    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".csv"

    def load(self, path: Path) -> list[LoadedSection]:
        text = path.read_text(encoding="utf-8")
        return [LoadedSection(text=text)] if text.strip() else []


class JSONLoader(DocumentLoader):
    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".json"

    def load(self, path: Path) -> list[LoadedSection]:
        raw = path.read_text(encoding="utf-8")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Malformed JSON: still index the raw text rather than
            # failing ingestion outright -- it's still real content.
            return [LoadedSection(text=raw)] if raw.strip() else []
        pretty = json.dumps(data, indent=2, ensure_ascii=False)
        return [LoadedSection(text=pretty)] if pretty.strip() else []


_EDGE_LINES = 3
_MIN_PAGES_FOR_HEADER = 3


def _header_key(line: str) -> str:
    # Page numbers differ from page to page; everything else must match.
    return re.sub(r"\d+", "#", " ".join(line.split()))


def strip_running_headers(pages: list[str]) -> list[str]:
    """Remove lines repeated at the top or bottom of most pages (journal
    name, page number). Left in, they became tiny chunks that outranked
    the real text: one paper's header took 3 of 4 retrieval slots."""
    split = [[line for line in page.splitlines() if line.strip()] for page in pages]
    counts: Counter[str] = Counter()
    for lines in split:
        counts.update({_header_key(line) for line in lines[:_EDGE_LINES] + lines[-_EDGE_LINES:]})
    needed = max(_MIN_PAGES_FOR_HEADER, len(pages) // 2)
    # Only words or a bare page number: a row of figures ("#.# #.# #.#")
    # can repeat as a pattern without being a header.
    repeated = {
        key for key, count in counts.items()
        if count >= needed and (key == "#" or len(re.findall(r"[A-Za-z]", key)) >= 4)
    }

    cleaned = []
    for lines in split:
        last = len(lines) - _EDGE_LINES
        cleaned.append("\n".join(
            line for i, line in enumerate(lines)
            if not ((i < _EDGE_LINES or i >= last) and _header_key(line) in repeated)
        ))
    return cleaned


class PDFLoader(DocumentLoader):
    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".pdf"

    def load(self, path: Path) -> list[LoadedSection]:
        from pypdf import PdfReader  # imported lazily -- only needed when a PDF is actually loaded

        reader = PdfReader(str(path))
        sections: list[LoadedSection] = []
        pages = strip_running_headers([page.extract_text() or "" for page in reader.pages])
        for i, page_text in enumerate(pages):
            text = page_text.strip()
            if text:  # a page with no extractable text contributes nothing, not a guessed/empty entry
                sections.append(LoadedSection(text=text, page_number=i + 1))
        return sections


def default_loaders() -> list[DocumentLoader]:
    return [TextLoader(), MarkdownLoader(), CSVLoader(), JSONLoader(), PDFLoader()]
