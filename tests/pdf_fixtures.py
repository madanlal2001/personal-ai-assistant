"""
Hand-built minimal valid PDF construction, for test fixtures only.

Not downloaded from anywhere (the Phase 5B instructions explicitly want
the test repository to stay reproducible without depending on external
downloads) and not generated via a PDF-writing library (avoids adding a
dependency purely to create test fixtures). This writes raw PDF syntax
directly: a Catalog, a Pages tree, one Page object + one content stream
per page (Helvetica base14 font, no embedded font needed), and a
correctly-offset xref table. Verified against pypdf (the library the
app actually uses to read PDFs) before being relied on elsewhere.
"""

from __future__ import annotations


def build_minimal_pdf(pages: list[str]) -> bytes:
    if not pages:
        raise ValueError("pages must not be empty")

    n_pages = len(pages)
    page_obj_start = 3
    content_obj_start = page_obj_start + n_pages
    font_obj_num = content_obj_start + n_pages

    kids = " ".join(f"{page_obj_start + i} 0 R" for i in range(n_pages))
    catalog = b"<< /Type /Catalog /Pages 2 0 R >>"
    pages_obj = f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode()

    page_objs: list[bytes] = []
    content_objs: list[bytes] = []
    for i, text in enumerate(pages):
        content_num = content_obj_start + i
        page_objs.append(
            (
                f"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 {font_obj_num} 0 R >> >> "
                f"/MediaBox [0 0 612 792] /Contents {content_num} 0 R >>"
            ).encode()
        )
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_content = f"BT /F1 18 Tf 72 720 Td ({escaped}) Tj ET".encode()
        content_objs.append(
            f"<< /Length {len(stream_content)} >>\nstream\n".encode() + stream_content + b"\nendstream"
        )

    font_obj = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"

    all_objects: list[bytes] = [catalog, pages_obj] + page_objs + content_objs + [font_obj]

    buf = bytearray()
    buf += b"%PDF-1.4\n"
    offsets = [0]
    for idx, obj_body in enumerate(all_objects, start=1):
        offsets.append(len(buf))
        buf += f"{idx} 0 obj\n".encode()
        buf += obj_body
        buf += b"\nendobj\n"

    xref_offset = len(buf)
    n_objects = len(all_objects) + 1
    buf += f"xref\n0 {n_objects}\n".encode()
    buf += b"0000000000 65535 f \n"
    for off in offsets[1:]:
        buf += f"{off:010d} 00000 n \n".encode()
    buf += f"trailer\n<< /Size {n_objects} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF".encode()

    return bytes(buf)
