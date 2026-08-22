"""
Generates data/documents/rag_demo_paper.pdf: a small, locally-built,
synthetic PDF used to demonstrate genuine PDF ingestion end-to-end.

This is NOT a downloaded research paper -- per the Phase 5B instructions
("Do NOT depend on downloading external content... A user-provided/local
PDF is preferable"), no PDF was available locally and none was
downloaded. Instead this reuses the same hand-built minimal-PDF writer
used for PDFLoader's unit tests (tests/pdf_fixtures.py) to produce a
short multi-page PDF with real, extractable text and a few distinct
facts per page -- enough to prove PDFLoader's page-level text extraction
and page-number attribution genuinely work, without claiming to be a
real publication.

Run once: .venv/bin/python scripts/make_demo_pdf.py
"""

from __future__ import annotations

from pathlib import Path

from tests.pdf_fixtures import build_minimal_pdf

PAGES = [
    "Synthetic Demo Paper (locally generated, not a real publication). "
    "Page 1: Abstract. This note demonstrates PDFLoader page-level text "
    "extraction. The demo constant on this page is ALPHA-1001.",
    "Page 2: Methodology. This page exists to prove multi-page extraction "
    "with correct page numbering works. The demo constant on this page "
    "is BRAVO-2002.",
    "Page 3: Conclusion. The demo constant on this page is CHARLIE-3003. "
    "Page numbers must never be fabricated by the retrieval system.",
]


def main() -> None:
    out_path = Path("data/documents/rag_demo_paper.pdf")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(build_minimal_pdf(PAGES))
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes, {len(PAGES)} pages)")


if __name__ == "__main__":
    main()
