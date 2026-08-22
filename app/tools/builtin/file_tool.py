"""
FileTool: read/analyze files from a fixed, allowed documents directory
(data/documents/ by default).

SECURITY DESIGN:
- Requested paths are always treated as relative to the base directory.
  Absolute paths are rejected outright (pathlib would otherwise silently
  discard the base directory when joining an absolute path -- see
  `_resolve_safe_path`).
- The resolved path must land inside the resolved base directory
  (`Path.resolve()` collapses '..' before the containment check), which
  blocks path traversal.
- Files above MAX_FILE_SIZE_BYTES are rejected rather than read into
  memory.
- Output going back to the model is bounded (MAX_READ_CHARS,
  MAX_SAMPLE_ROWS, MAX_JSON_PREVIEW_CHARS) so a large file can't blow up
  the context window.
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

from app.tools.base import Tool, ToolResult

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # reject rather than load anything larger
MAX_READ_CHARS = 4000                    # cap on raw text returned by action="read"
MAX_TEXT_PREVIEW_LINES = 20              # lines shown by action="analyze" on txt/md
MAX_SAMPLE_ROWS = 5                      # CSV sample rows included in analysis
MAX_JSON_PREVIEW_CHARS = 2000            # cap on serialized JSON analysis output
SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".json"}


class FileToolError(Exception):
    """Raised for any rejected path or malformed file content."""


class FileTool(Tool):
    def __init__(self, base_dir: str | Path = "data/documents") -> None:
        self._base_dir = Path(base_dir).resolve()
        self._base_dir.mkdir(parents=True, exist_ok=True)

    @property
    def name(self) -> str:
        return "file_tool"

    @property
    def description(self) -> str:
        return (
            "Read or analyze a file from the assistant's documents directory "
            "(.txt, .md, .csv, .json only). Use action='analyze' (default) for "
            "structured metadata: row/column counts, column types, numeric "
            "column stats (mean/min/max), missing-value counts, and a small "
            "sample -- this is the best choice for questions like 'how many "
            "rows' or 'average of column X'. Use action='read' for truncated "
            "raw text, useful for summarizing prose in a .txt/.md file. Only "
            "files inside the documents directory can be accessed; give just "
            "the filename, not an absolute path."
        )

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Filename relative to the documents directory, e.g. 'notes.md' or 'test_data.csv'.",
                },
                "action": {
                    "type": "string",
                    "enum": ["analyze", "read"],
                    "description": "'analyze' (default) returns structured metadata. 'read' returns truncated raw text.",
                },
            },
            "required": ["path"],
        }

    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        start = time.monotonic()
        path_arg = arguments.get("path", "")
        action = arguments.get("action", "analyze")

        try:
            resolved = self._resolve_safe_path(path_arg)
        except FileToolError as exc:
            return ToolResult(success=False, error=str(exc), metadata={"path": path_arg})

        if not resolved.exists() or not resolved.is_file():
            return ToolResult(success=False, error=f"file not found: {path_arg}", metadata={"path": path_arg})

        size = resolved.stat().st_size
        if size > MAX_FILE_SIZE_BYTES:
            return ToolResult(
                success=False,
                error=f"file too large ({size} bytes); max allowed is {MAX_FILE_SIZE_BYTES} bytes",
                metadata={"path": path_arg, "size_bytes": size},
            )

        suffix = resolved.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            return ToolResult(
                success=False,
                error=f"unsupported file type '{suffix}'; supported: {sorted(SUPPORTED_EXTENSIONS)}",
                metadata={"path": path_arg},
            )

        try:
            if action == "read":
                output, extra_metadata = self._read(resolved)
            else:
                output, extra_metadata = self._analyze(resolved, suffix)
        except FileToolError as exc:
            return ToolResult(success=False, error=str(exc), metadata={"path": path_arg})
        except UnicodeDecodeError:
            return ToolResult(success=False, error="file is not valid UTF-8 text", metadata={"path": path_arg})

        metadata = {
            "path": path_arg,
            "file_type": suffix.lstrip("."),
            "size_bytes": size,
            "execution_seconds": round(time.monotonic() - start, 4),
            **extra_metadata,
        }
        return ToolResult(success=True, output=output, metadata=metadata)

    def _resolve_safe_path(self, requested_path: str) -> Path:
        if not requested_path or not requested_path.strip():
            raise FileToolError("path must not be empty")
        if Path(requested_path).is_absolute():
            raise FileToolError(f"absolute paths are not allowed: {requested_path!r}")

        candidate = (self._base_dir / requested_path).resolve()
        if candidate != self._base_dir and self._base_dir not in candidate.parents:
            raise FileToolError(f"path '{requested_path}' escapes the allowed documents directory")
        return candidate

    # -- read: truncated raw content --------------------------------------

    def _read(self, path: Path) -> tuple[str, dict[str, Any]]:
        text = path.read_text(encoding="utf-8")
        truncated = len(text) > MAX_READ_CHARS
        content = text[:MAX_READ_CHARS]
        if truncated:
            content += f"\n...[truncated, showing first {MAX_READ_CHARS} of {len(text)} characters]"
        return content, {"truncated": truncated, "total_chars": len(text)}

    # -- analyze: structured metadata --------------------------------------

    def _analyze(self, path: Path, suffix: str) -> tuple[str, dict[str, Any]]:
        if suffix == ".csv":
            return self._analyze_csv(path)
        if suffix == ".json":
            return self._analyze_json(path)
        return self._analyze_text(path)

    def _analyze_text(self, path: Path) -> tuple[str, dict[str, Any]]:
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        words = text.split()
        preview_lines = lines[:MAX_TEXT_PREVIEW_LINES]
        preview = "\n".join(preview_lines)
        if len(preview) > MAX_READ_CHARS:
            preview = preview[:MAX_READ_CHARS] + "...[truncated]"
        summary = {
            "line_count": len(lines),
            "word_count": len(words),
            "char_count": len(text),
        }
        output = json.dumps({**summary, "preview": preview})
        return output, summary

    def _analyze_csv(self, path: Path) -> tuple[str, dict[str, Any]]:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            rows = list(reader)

        column_stats: dict[str, Any] = {}
        for col in fieldnames:
            values = [row.get(col) for row in rows]
            missing = sum(1 for v in values if v is None or v == "")
            numeric_values: list[float] = []
            is_numeric = True
            for v in values:
                if v is None or v == "":
                    continue
                try:
                    numeric_values.append(float(v))
                except ValueError:
                    is_numeric = False
                    break
            if is_numeric and numeric_values:
                column_stats[col] = {
                    "dtype": "numeric",
                    "missing": missing,
                    "mean": round(statistics.fmean(numeric_values), 6),
                    "min": min(numeric_values),
                    "max": max(numeric_values),
                }
            else:
                column_stats[col] = {"dtype": "text", "missing": missing}

        sample_rows = rows[:MAX_SAMPLE_ROWS]
        summary = {
            "row_count": len(rows),
            "column_count": len(fieldnames),
            "columns": fieldnames,
            "column_stats": column_stats,
            "sample_rows": sample_rows,
        }
        output = json.dumps(summary, default=str)
        if len(output) > MAX_JSON_PREVIEW_CHARS:
            # Wide/tall CSVs: drop sample rows first to stay bounded, since
            # column_stats is the part most likely to answer the question.
            summary["sample_rows"] = sample_rows[:1]
            output = json.dumps(summary, default=str)
            if len(output) > MAX_JSON_PREVIEW_CHARS:
                output = output[:MAX_JSON_PREVIEW_CHARS] + "...[truncated]"

        return output, {"row_count": len(rows), "column_count": len(fieldnames)}

    def _analyze_json(self, path: Path) -> tuple[str, dict[str, Any]]:
        text = path.read_text(encoding="utf-8")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise FileToolError(f"malformed JSON: {exc}") from exc

        summary = self._describe_json(data)
        output = json.dumps(summary, default=str)
        if len(output) > MAX_JSON_PREVIEW_CHARS:
            output = output[:MAX_JSON_PREVIEW_CHARS] + "...[truncated]"
        return output, {"top_level_type": summary.get("type")}

    @staticmethod
    def _describe_json(data: Any) -> dict[str, Any]:
        if isinstance(data, dict):
            return {"type": "object", "key_count": len(data), "keys": list(data.keys())[:50]}
        if isinstance(data, list):
            return {"type": "array", "length": len(data), "sample": data[:5]}
        return {"type": type(data).__name__, "value": data}
