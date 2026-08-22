import json

from app.rag.loaders import CSVLoader, JSONLoader, MarkdownLoader, PDFLoader, TextLoader
from tests.pdf_fixtures import build_minimal_pdf


def test_text_loader(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("Plain text content.", encoding="utf-8")

    loader = TextLoader()
    assert loader.supports(path) is True
    sections = loader.load(path)

    assert len(sections) == 1
    assert sections[0].text == "Plain text content."
    assert sections[0].page_number is None


def test_text_loader_empty_file_returns_no_sections(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("", encoding="utf-8")

    sections = TextLoader().load(path)

    assert sections == []


def test_markdown_loader(tmp_path):
    path = tmp_path / "notes.md"
    path.write_text("# Title\n\nSome content.", encoding="utf-8")

    loader = MarkdownLoader()
    assert loader.supports(path) is True
    sections = loader.load(path)

    assert len(sections) == 1
    assert "# Title" in sections[0].text


def test_csv_loader(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("id,value\n1,10\n2,20\n", encoding="utf-8")

    loader = CSVLoader()
    assert loader.supports(path) is True
    sections = loader.load(path)

    assert len(sections) == 1
    assert "id,value" in sections[0].text


def test_json_loader_pretty_prints(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"a": 1, "b": [1, 2, 3]}), encoding="utf-8")

    loader = JSONLoader()
    assert loader.supports(path) is True
    sections = loader.load(path)

    assert len(sections) == 1
    assert '"a": 1' in sections[0].text  # pretty-printed, not minified


def test_json_loader_malformed_json_falls_back_to_raw_text(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not valid json", encoding="utf-8")

    sections = JSONLoader().load(path)

    assert len(sections) == 1
    assert sections[0].text == "{not valid json"


def test_pdf_loader_extracts_text_per_page(tmp_path):
    path = tmp_path / "paper.pdf"
    path.write_bytes(build_minimal_pdf(["First page about refrigerants.", "Second page about screening methods."]))

    loader = PDFLoader()
    assert loader.supports(path) is True
    sections = loader.load(path)

    assert len(sections) == 2
    assert sections[0].page_number == 1
    assert "refrigerants" in sections[0].text
    assert sections[1].page_number == 2
    assert "screening" in sections[1].text


def test_loaders_reject_unsupported_extension(tmp_path):
    path = tmp_path / "program.exe"
    path.write_bytes(b"binary")

    assert TextLoader().supports(path) is False
    assert MarkdownLoader().supports(path) is False
    assert CSVLoader().supports(path) is False
    assert JSONLoader().supports(path) is False
    assert PDFLoader().supports(path) is False
