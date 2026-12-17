import hashlib
import os

import pytest

from app import main as cli
from app.core.interfaces import ModelResponse
from app.notes import NotesFolder, NotesRetriever, fit_to_budget, is_notes_question, is_review_request
from tests.fakes import FakeMemoryStore
from tests.test_cli import make_settings


class RecordingProvider:
    def __init__(self):
        self.calls = []

    def chat(self, messages, *, model=None, tools=None, **kwargs):
        self.calls.append((messages, tools))
        return ModelResponse(content="an answer", tool_calls=[], model="fake")


@pytest.fixture
def notes_dir(tmp_path):
    root = tmp_path / "notes"
    (root / "daily_logs").mkdir(parents=True)
    (root / ".git").mkdir()
    (root / ".git" / "secret.md").write_text("hidden content")
    (root / "thesis.md").write_text("# Thesis\nFix the data pipeline.")
    (root / "placement.md").write_text("# Placement\nDo mock interviews.")
    (root / "goals.md").write_text("")
    (root / "today.md").write_text("# Focus\nLast Updated:\n1.\n2.\n---\n-\nNext Action:\n")
    (root / "weekly_review_prompt.md").write_text("Review my logs critically.")
    return root


def _snapshot(root):
    return {
        str(p.relative_to(root)): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
        for p in root.rglob("*") if p.is_file()
    }


def _ask(text, notes_dir, tmp_path, provider):
    settings = make_settings(sqlite_db_path=str(tmp_path / "t.db"))
    folder = NotesFolder(notes_dir)
    store = FakeMemoryStore()
    agent, retriever = cli.build_notes_agent(settings, provider, store, folder)
    return cli._handle_notes_input(text, folder, agent, retriever, store.create_session().id)


def test_blank_templates_hidden_files_and_prompts_are_not_facts(notes_dir):
    folder = NotesFolder(notes_dir)
    assert [n.path for n in folder.notes()] == ["placement.md", "thesis.md"]
    assert folder.blank_paths() == ["goals.md", "today.md"]


def test_symlink_outside_folder_is_ignored(notes_dir, tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text("private elsewhere")
    os.symlink(outside, notes_dir / "link.md")
    assert "link.md" not in [n.path for n in NotesFolder(notes_dir).notes()]


def test_topic_selection_and_general_fallback(notes_dir):
    folder = NotesFolder(notes_dir)
    assert [n.path for n in folder.select("How is my thesis going?")] == ["thesis.md"]
    assert [n.path for n in folder.select("What should I focus on?")] == ["placement.md", "thesis.md"]


def test_edits_are_seen_immediately(notes_dir):
    retriever = NotesRetriever(NotesFolder(notes_dir))
    (notes_dir / "thesis.md").write_text("Brand new status.")
    assert "Brand new status." in retriever.retrieve("my thesis", 10)[0].chunk.text


def test_recent_logs_newest_first_and_capped(notes_dir):
    for day in range(1, 11):
        (notes_dir / "daily_logs" / f"2026-12-{day:02d}.md").write_text(f"Worked on day {day}.")
    logs = NotesFolder(notes_dir).recent_logs()
    assert len(logs) == 7
    assert logs[0].path == "daily_logs/2026-12-10.md"


def test_budget_limits_total_size(notes_dir):
    for i in range(6):
        (notes_dir / f"big{i}.md").write_text("word " * 600)
    notes = NotesFolder(notes_dir).notes()
    kept = fit_to_budget(notes)
    assert [n.path for n in kept] == [n.path for n in notes]  # nothing dropped
    assert sum(len(n.text) for n in kept) < 9500
    by_path = {n.path: n for n in kept}
    assert by_path["big0.md"].partial
    assert not by_path["thesis.md"].partial


@pytest.mark.parametrize("text", [
    "What should I focus on this week?", "What are my current thesis challenges?",
    "What are my placement weaknesses?", "Plan my day",
    "what is my biggest goal ?", "what to do today ?", "What do I need to do this week?", "what are my tasks",
    "What is the current challenge in my solar panel project?",
])
def test_notes_questions_recognised(text):
    assert is_notes_question(text)


@pytest.mark.parametrize("text", [
    "What is 823 * 47?", "What does project_notes.md say?", "What is a thesis?",
    "Search the web for my thesis topic", "Remember that my thesis is due in May", "who is my friend?",
    "what to do when python raises a KeyError?", "What can I do with a CSV file?",
])
def test_other_questions_not_captured(text):
    assert not is_notes_question(text)


def test_review_phrases():
    assert is_review_request("Review my last 7 days")
    assert is_review_request("review my week")
    assert not is_review_request("review my code")


def test_no_tools_offered_even_with_web_keywords_and_notes_unchanged(notes_dir, tmp_path):
    before = _snapshot(notes_dir)
    provider = RecordingProvider()
    assert _ask("What should I focus on today and this week?", notes_dir, tmp_path, provider)
    messages, tools = provider.calls[0]
    assert not tools
    assert any("Do mock interviews." in m.content for m in messages)
    assert _snapshot(notes_dir) == before


def test_review_without_logs_does_not_call_model(notes_dir, tmp_path, capsys):
    provider = RecordingProvider()
    assert _ask("/review", notes_dir, tmp_path, provider)
    assert provider.calls == []
    assert "no daily logs" in capsys.readouterr().out


def test_review_uses_prompt_file_and_only_logs(notes_dir, tmp_path):
    (notes_dir / "daily_logs" / "2026-12-15.md").write_text("Finished the GNN run.")
    provider = RecordingProvider()
    assert _ask("/review", notes_dir, tmp_path, provider)
    text = "\n".join(m.content for m in provider.calls[0][0])
    assert "Review my logs critically." in text and "Finished the GNN run." in text
    assert "Do mock interviews." not in text


def test_not_connected(capsys):
    assert cli._handle_notes_input("/notes", None, None, None, "s")
    assert "not connected" in capsys.readouterr().out
    assert not cli._handle_notes_input("What should I focus on?", None, None, None, "s")


def test_project_question_reads_thesis_and_placement(notes_dir):
    question = "What is the current challenge in my solar panel project?"
    assert [n.path for n in NotesFolder(notes_dir).select(question)] == ["placement.md", "thesis.md"]
