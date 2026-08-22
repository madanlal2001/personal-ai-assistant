import json

import pytest

from app.tools.builtin import file_tool as file_tool_module
from app.tools.builtin.file_tool import FileTool


@pytest.fixture
def tool(tmp_path):
    return FileTool(base_dir=tmp_path)


def write(tmp_path, name: str, content: str) -> None:
    (tmp_path / name).write_text(content, encoding="utf-8")


def test_read_txt(tool, tmp_path):
    write(tmp_path, "sample.txt", "hello world\nsecond line\n")

    result = tool.execute({"path": "sample.txt", "action": "read"})

    assert result.success is True
    assert "hello world" in result.output
    assert result.metadata["file_type"] == "txt"


def test_analyze_markdown(tool, tmp_path):
    write(tmp_path, "notes.md", "# Title\n\nSome content here.\nMore text.\n")

    result = tool.execute({"path": "notes.md"})  # default action = analyze

    assert result.success is True
    data = json.loads(result.output)
    assert data["line_count"] == 4
    assert "Title" in data["preview"]


def test_analyze_csv_valid(tool, tmp_path):
    write(tmp_path, "test_data.csv", "id,value\n1,10\n2,20\n3,30\n")

    result = tool.execute({"path": "test_data.csv", "action": "analyze"})

    assert result.success is True
    data = json.loads(result.output)
    assert data["row_count"] == 3
    assert data["column_count"] == 2
    assert data["columns"] == ["id", "value"]
    assert data["column_stats"]["value"]["dtype"] == "numeric"
    assert data["column_stats"]["value"]["mean"] == pytest.approx(20.0)
    assert result.metadata["row_count"] == 3


def test_analyze_json_object(tool, tmp_path):
    write(tmp_path, "config.json", json.dumps({"a": 1, "b": 2, "c": 3}))

    result = tool.execute({"path": "config.json"})

    assert result.success is True
    data = json.loads(result.output)
    assert data["type"] == "object"
    assert data["key_count"] == 3


def test_analyze_json_array(tool, tmp_path):
    write(tmp_path, "items.json", json.dumps([1, 2, 3, 4, 5]))

    result = tool.execute({"path": "items.json"})

    assert result.success is True
    data = json.loads(result.output)
    assert data["type"] == "array"
    assert data["length"] == 5


def test_missing_file(tool):
    result = tool.execute({"path": "does_not_exist.txt"})
    assert result.success is False
    assert "not found" in result.error


def test_path_traversal_relative_rejected(tool, tmp_path):
    # A real file that exists just outside the allowed base_dir.
    (tmp_path.parent / "secret.txt").write_text("top secret", encoding="utf-8")

    result = tool.execute({"path": "../secret.txt"})

    assert result.success is False
    assert "escapes" in result.error


def test_path_traversal_absolute_rejected(tool):
    result = tool.execute({"path": "/etc/passwd"})
    assert result.success is False
    assert "absolute paths are not allowed" in result.error


def test_malformed_json_reports_error_without_crashing(tool, tmp_path):
    write(tmp_path, "broken.json", "{not valid json")

    result = tool.execute({"path": "broken.json"})

    assert result.success is False
    assert "malformed JSON" in result.error


def test_empty_csv_does_not_crash(tool, tmp_path):
    write(tmp_path, "empty.csv", "col_a,col_b\n")

    result = tool.execute({"path": "empty.csv"})

    assert result.success is True
    data = json.loads(result.output)
    assert data["row_count"] == 0
    assert data["columns"] == ["col_a", "col_b"]


def test_unsupported_extension_rejected(tool, tmp_path):
    write(tmp_path, "program.exe", "binary-ish content")

    result = tool.execute({"path": "program.exe"})

    assert result.success is False
    assert "unsupported file type" in result.error


def test_file_too_large_rejected(tool, tmp_path, monkeypatch):
    monkeypatch.setattr(file_tool_module, "MAX_FILE_SIZE_BYTES", 10)
    write(tmp_path, "big.txt", "this file is definitely more than ten bytes long")

    result = tool.execute({"path": "big.txt"})

    assert result.success is False
    assert "too large" in result.error


def test_empty_path_rejected(tool):
    result = tool.execute({"path": ""})
    assert result.success is False
