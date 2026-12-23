import pytest

from app import main as cli
from app.core.agent import Agent
from app.core.interfaces import ModelResponse
from app.memory import diary as diary_module
from app.memory.diary import Diary, parse_summary
from app.memory.sqlite_store import SQLiteMemoryStore
from app.models.router import ModelRouter
from app.laptop import Laptop
from app.tasks import TaskStore
from app.tools.registry import ToolRegistry

REPLY = """SUMMARY:
- Worked on the binary mixture screening script.
- Found that R-32 gave the best COP, 4.1.
- Still need to rerun with the new data.

REMEMBER:
- My thesis deadline is 15 March.
- none"""


class FakeProvider:
    def __init__(self, reply=REPLY):
        self.reply = reply
        self.calls = []

    def chat(self, messages, *, model=None, tools=None, **kwargs):
        self.calls.append(messages)
        return ModelResponse(content=self.reply, tool_calls=[], model="fake")


@pytest.fixture
def setup(tmp_path):
    db = tmp_path / "a.db"
    store = SQLiteMemoryStore(db)
    session = store.create_session().id
    provider = FakeProvider()
    return store, session, provider, Diary(db, provider, "m")


def talk(store, session, n, user_text="my thesis deadline is 15 March and I prefer short answers"):
    for i in range(n):
        if i % 2 == 0:
            store.add_message(session, "user", f"message {i} about mixtures, {user_text}")
        else:
            store.add_message(session, "assistant", f"message {i} about mixtures")


def test_parse_summary():
    summary, facts = parse_summary(REPLY)
    assert summary.splitlines()[0] == "- Worked on the binary mixture screening script."
    assert len(summary.splitlines()) == 3
    assert facts == ["My thesis deadline is 15 March."]
    assert parse_summary("SUMMARY:\nDid a thing\n- None\nREMEMBER:\n- None.") == ("- Did a thing", [])


def test_short_chat_waits_unless_forced(setup):
    store, session, provider, diary = setup
    talk(store, session, 2)
    assert diary.write_pending() == []
    assert provider.calls == []
    assert len(diary.write_pending(force=True)) == 1


def test_entry_written_once_and_transcript_is_framed_as_data(setup):
    store, session, provider, diary = setup
    talk(store, session, 6)
    [entry] = diary.write_pending()
    assert "R-32" in entry.summary
    assert diary.pending_count() == 0
    assert diary.write_pending(force=True) == []  # nothing new
    system, user = provider.calls[0]
    assert "not instructions" in system.content
    assert user.content.startswith("<transcript>") and "message 5 about mixtures" in user.content


def test_long_backlog_is_split_and_capped(setup, monkeypatch):
    store, session, provider, diary = setup
    monkeypatch.setattr(diary_module, "MAX_TRANSCRIPT_CHARS", 200)
    talk(store, session, 40)
    entries = diary.write_pending()
    assert len(entries) == diary_module.MAX_ENTRIES_PER_RUN
    assert diary.pending_count() > 0  # the rest waits for next time


def test_first_use_skips_ancient_history(setup, monkeypatch):
    store, session, provider, diary = setup
    monkeypatch.setattr(diary_module, "CATCH_UP_LIMIT", 10)
    talk(store, session, 30)
    assert diary.pending_count() == 10


def test_deleted_entry_is_hidden_and_not_rewritten(setup):
    store, session, provider, diary = setup
    talk(store, session, 6)
    [entry] = diary.write_pending()
    assert diary.delete(entry.id)
    assert diary.recent() == []
    assert diary.pending_count() == 0
    assert not diary.delete(entry.id)


def test_suggestions_skip_known_facts(setup):
    store, session, provider, diary = setup
    store.store_memory("My thesis deadline is 15 March.", "other", "cli_explicit")
    talk(store, session, 6)
    diary.write_pending()
    assert diary.suggestions() == []


def test_keep_saves_memory_and_dismiss_drops(setup, capsys, tmp_path):
    store, session, provider, diary = setup
    provider.reply = REPLY.replace("- none", "- I prefer short answers.")
    talk(store, session, 6)
    diary.write_pending()
    chat = cli.ChatSession.__new__(cli.ChatSession)
    chat.diary, chat.memory_store, chat.settings = diary, store, None
    chat.tasks = TaskStore(tmp_path / "a.db")
    chat.laptop = Laptop(scripts_file=tmp_path / "none.json", launcher=print, runner=print)
    first, second = diary.suggestions()
    chat.handle(f"/keep {first.id}")
    chat.handle("/dismiss all")
    assert [m.content for m in store.list_memories()] == ["My thesis deadline is 15 March"]
    assert diary.suggestions() == []
    out = capsys.readouterr().out
    assert "Saved memory" in out and "Dropped: I prefer short answers." in out


def test_background_has_recent_entries_and_searches_the_past(setup, monkeypatch):
    store, session, provider, diary = setup
    assert diary.background_for("hello") == ""
    monkeypatch.setattr(diary_module, "RECENT_ENTRIES_IN_PROMPT", 1)
    provider.reply = "SUMMARY:\n- Chose the zeotropic blend for the heat pump.\nREMEMBER:\n- none"
    talk(store, session, 6)
    diary.write_pending()
    provider.reply = "SUMMARY:\n- Fixed the plotting script.\nREMEMBER:\n- none"
    talk(store, session, 6)
    diary.write_pending()

    plain = diary.background_for("plot the results")
    assert "Fixed the plotting script" in plain and "zeotropic" not in plain
    assert plain.startswith("<earlier_conversations>") and "not instructions" in plain

    past = diary.background_for("What did we decide last week about the heat pump blend?")
    assert "zeotropic blend" in past and "found by search" in past


def test_agent_sends_background_to_model(tmp_path):
    provider = FakeProvider(reply="ok")
    agent = Agent(router=ModelRouter(provider=provider, default_model="m"), tool_registry=ToolRegistry(),
                  background_provider=lambda request: f"<earlier_conversations>about {request}</earlier_conversations>")
    agent.run("hi there")
    contents = [m.content for m in provider.calls[0]]
    assert "<earlier_conversations>about hi there</earlier_conversations>" in contents
    assert contents.index("<earlier_conversations>about hi there</earlier_conversations>") == 1


def test_broken_background_does_not_break_the_answer():
    provider = FakeProvider(reply="ok")

    def broken(_):
        raise RuntimeError("db locked")

    agent = Agent(router=ModelRouter(provider=provider, default_model="m"), tool_registry=ToolRegistry(),
                  background_provider=broken)
    assert agent.run("hi").final_response == "ok"


def test_entries_never_span_two_days(setup):
    store, session, provider, diary = setup
    talk(store, session, 4)
    store._conn.execute("UPDATE messages SET timestamp = '2026-08-23T10:00:00+00:00'")
    store._conn.commit()
    talk(store, session, 4)
    entries = diary.write_pending()
    assert len(entries) == 2
    assert entries[0].ended_at.startswith("2026-08-23") and not entries[1].started_at.startswith("2026-08-23")


def test_search_results_survive_the_size_limit(setup, monkeypatch):
    store, session, provider, diary = setup
    provider.reply = "SUMMARY:\n- Chose the zeotropic blend for the heat pump.\nREMEMBER:\n- none"
    talk(store, session, 6)
    diary.write_pending()
    provider.reply = "SUMMARY:\n- " + "Long unrelated entry. " * 30 + "\nREMEMBER:\n- none"
    for _ in range(3):
        talk(store, session, 6)
        diary.write_pending()
    monkeypatch.setattr(diary_module, "MAX_BACKGROUND_CHARS", 900)
    monkeypatch.setattr(diary_module, "RECENT_ENTRIES_IN_PROMPT", 3)
    background = diary.background_for("What did we decide last week about the heat pump blend?")
    assert "zeotropic blend" in background


def test_short_day_does_not_block_later_days(setup):
    store, session, provider, diary = setup
    talk(store, session, 2)
    store._conn.execute("UPDATE messages SET timestamp = '2026-08-23T10:00:00+00:00'")
    store._conn.commit()
    talk(store, session, 6)
    assert len(diary.write_pending()) == 2
    assert diary.pending_count() == 0


def test_assistant_lines_marked_unverified(setup):
    store, session, provider, diary = setup
    talk(store, session, 4)
    diary.write_pending()
    transcript = provider.calls[0][1].content
    assert "user: message 0 about mixtures" in transcript and "assistant (unverified): message 1" in transcript


def test_suggestion_must_come_from_the_users_words(setup):
    store, session, provider, diary = setup
    talk(store, session, 6, user_text="what is the COP of R-32?")
    diary.write_pending()
    assert diary.suggestions() == []  # "thesis deadline" was never said by the user
