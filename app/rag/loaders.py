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


class PDFLoader(DocumentLoader):
    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".pdf"

    def load(self, path: Path) -> list[LoadedSection]:
        from pypdf import PdfReader  # imported lazily -- only needed when a PDF is actually loaded

        reader = PdfReader(str(path))
        sections: list[LoadedSection] = []
        for i, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:  # a page with no extractable text contributes nothing, not a guessed/empty entry
                sections.append(LoadedSection(text=text, page_number=i + 1))
        return sections


def default_loaders() -> list[DocumentLoader]:
    return [TextLoader(), MarkdownLoader(), CSVLoader(), JSONLoader(), PDFLoader()]
