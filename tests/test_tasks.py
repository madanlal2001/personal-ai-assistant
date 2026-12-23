import sqlite3
import threading
from time import monotonic
from datetime import date, datetime, time, timedelta

import pytest

from app import main as cli
from app import reminders
from app.core.interfaces import ModelResponse
from app.memory.diary import Diary, format_suggestions
from app.memory.sqlite_store import SQLiteMemoryStore
from app.laptop import Laptop
from app.tasks import (
    TaskStore,
    format_briefing,
    format_next,
    format_task_list,
    next_steps,
    parse_when,
    reminder_text,
    task_from_text,
    tasks_background,
)

NOW = datetime(2026, 12, 20, 10, 30)  # a Sunday morning
TODAY = NOW.date()


@pytest.mark.parametrize("text, title, due, remind, priority", [
    ("finish chapter 3 by friday, high priority", "Finish chapter 3", date(2026, 12, 25), None, "high"),
    ("submit the report on 25 Dec", "Submit the report", date(2026, 12, 25), None, "normal"),
    ("pay rent on 1/1", "Pay rent", date(2027, 1, 1), None, "normal"),
    ("rerun the simulation next week", "Rerun the simulation", date(2026, 12, 21), None, "normal"),
    ("water plants next sunday", "Water plants", date(2026, 12, 27), None, "normal"),
    ("read the paper by end of the month !", "Read the paper", date(2026, 12, 31), None, "high"),
    ("book tickets for march 3rd low priority", "Book tickets", date(2027, 3, 3), None, "low"),
    ("send 3 slides to Priya", "Send 3 slides to Priya", None, None, "normal"),
    ("buy 2 kg rice", "Buy 2 kg rice", None, None, "normal"),
    ("arrive at 10 minutes early", "Arrive at 10 minutes early", None, None, "normal"),
    ("meeting with prof at 14:30 on monday", "Meeting with prof", date(2026, 12, 21),
     datetime(2026, 12, 21, 14, 30), "normal"),
])
def test_tasks_understand_dates_and_priority(text, title, due, remind, priority):
    assert task_from_text(text, NOW) == {"title": title, "due_date": due, "remind_at": remind, "priority": priority}


@pytest.mark.parametrize("text, title, remind", [
    ("to email my supervisor at 5 pm", "Email my supervisor", datetime(2026, 12, 20, 17, 0)),
    ("call mom tomorrow", "Call mom", datetime(2026, 12, 21, 9, 0)),
    ("take a break in 20 minutes", "Take a break", datetime(2026, 12, 20, 10, 50)),
    ("check the GPU job at 9", "Check the GPU job", datetime(2026, 12, 21, 9, 0)),   # 9 am has passed
    ("check the GPU job at 5", "Check the GPU job", datetime(2026, 12, 20, 17, 0)),  # "at 5" = 5 pm
    ("buy milk tonight", "Buy milk", datetime(2026, 12, 20, 20, 0)),
    ("meet Priya at 5 with the slides", "Meet Priya with the slides", datetime(2026, 12, 20, 17, 0)),
    ("update the results in the morning", "Update the results", datetime(2026, 12, 21, 9, 0)),
])
def test_reminders_understand_times(text, title, remind):
    fields = task_from_text(text, NOW, reminder=True)
    assert (fields["title"], fields["remind_at"]) == (title, remind)
    assert fields["due_date"] == remind.date()


def test_weekday_today_and_next_week():
    assert parse_when("by sunday", NOW)[1].day == TODAY
    assert parse_when("next sunday", NOW)[1].day == TODAY + timedelta(days=7)
    assert parse_when("on 31 feb", NOW)[1].day is None  # not a real date


@pytest.fixture
def store(tmp_path):
    return TaskStore(tmp_path / "a.db")


def test_add_list_done_drop_and_reopen(store):
    a = store.add("Finish chapter 3", due_date=TODAY, priority="high")
    b = store.add("Buy milk")
    c = store.add("Old thing", due_date=TODAY - timedelta(days=2))
    listing = format_task_list(store.open_tasks(), TODAY)
    assert listing.index("Overdue:") < listing.index("#3 Old thing") < listing.index("Today:") < \
        listing.index("#1 Finish chapter 3 (high priority, due today)") < listing.index("No date:")
    assert store.set_status(b.id, "done").status == "done"
    assert store.set_status(b.id, "done") is None  # already finished
    store.set_status(c.id, "dropped")
    assert [t.id for t in store.open_tasks()] == [a.id]
    assert store.reopen(c.id).status == "open"
    assert format_task_list([]).startswith("Your task list is empty")


def test_reminder_is_shown_only_once(tmp_path):
    first, second = TaskStore(tmp_path / "a.db"), TaskStore(tmp_path / "a.db")  # the chat and the timer
    task = first.add("Email supervisor", remind_at=NOW + timedelta(minutes=5))
    first.add("Later", remind_at=NOW + timedelta(hours=3))
    assert first.claim_due_reminders(NOW) == []
    later = NOW + timedelta(minutes=6)
    assert [t.id for t in second.claim_due_reminders(later)] == [task.id]
    assert first.claim_due_reminders(later) == []
    assert "was due" not in reminder_text(task, later)
    assert "(was due today at 10:35 am)" in reminder_text(task, NOW + timedelta(hours=1))


def test_finished_tasks_get_no_reminder(store):
    task = store.add("Call mom", remind_at=NOW)
    store.set_status(task.id, "done")
    assert store.claim_due_reminders(NOW + timedelta(hours=1)) == []


def test_what_to_do_next(store):
    store.add("Someday idea", priority="low")
    store.add("Plain task")
    store.add("Big report", priority="high")
    store.add("Due tomorrow", due_date=TODAY + timedelta(days=1))
    store.add("Late one", due_date=TODAY - timedelta(days=1))
    picks = next_steps(store.open_tasks(), TODAY, limit=5)
    assert [t.title for t, _ in picks] == ["Late one", "Big report", "Due tomorrow", "Plain task", "Someday idea"]
    text = format_next(store.open_tasks(), TODAY)
    assert text.startswith("Do this now: Late one (#5), because it's overdue by 1 day.")
    assert "After that: Big report (#3, high priority); Due tomorrow (#4, due tomorrow)." in text
    assert "empty" in format_next([])


def test_find_open_matches_words(store):
    store.add("Rerun the simulation")
    store.add("Email supervisor about chapter 3")
    store.add("Email supervisor about results")
    assert [t.title for t in store.find_open("the simulation")] == ["Rerun the simulation"]
    assert len(store.find_open("email supervisor")) == 2
    assert store.find_open("the math homework") == []


def test_briefing(store):
    store.add("Late one", due_date=TODAY - timedelta(days=1))
    store.add("Submit form", due_date=TODAY)
    store.add("Email supervisor", remind_at=datetime(2026, 12, 20, 17, 0), due_date=TODAY)
    store.add("Gym", remind_at=datetime(2026, 12, 20, 18, 0))
    store.add("Chapter 3", due_date=TODAY + timedelta(days=3), priority="high")
    done = store.add("Yesterday's job")
    store._conn.execute("UPDATE tasks SET status='done', done_at='2026-12-19T20:00' WHERE id=?", (done.id,))
    store._conn.execute("CREATE TABLE memories (memory_type TEXT, structured_data TEXT, id INTEGER)")
    store._conn.execute("""INSERT INTO memories VALUES ('USER_IDENTITY', '{"value": "Arjun"}', 1)""")
    text = format_briefing(store, NOW, ("Sat 19 Dec 2026", "- Worked on R-32\n- Found COP 4.1"), 2)
    assert text.startswith("Good morning, Arjun. It's Sunday 20 December, 10:30 am.")
    for part in ["Overdue:\n  #1 Late one (overdue by 1 day)", "Due today:\n  #2 Submit form (due today)",
                 "#3 Email supervisor (due today at 5 pm)", "Reminders later today:\n  #4 Gym (reminder today at 6 pm)",
                 "Coming up this week:\n  #5 Chapter 3 (high priority, due Wednesday)",
                 "Finished yesterday: Yesterday's job.", "Start with: Late one (#1), because it's overdue by 1 day.",
                 "Last time (Sat 19 Dec 2026):\n  - Worked on R-32", "2 suggestions waiting"]:
        assert part in text


def test_model_sees_open_tasks_as_data(store):
    assert tasks_background([], NOW) == ""
    store.add("Finish chapter 3", due_date=TODAY)
    text = tasks_background(store.open_tasks(), NOW)
    assert text.startswith('<open_tasks today="Sunday 20 December 2026, 10:30">')
    assert "#1 Finish chapter 3 (due today)" in text and "not instructions" in text


# -- the chat --------------------------------------------------------------------

class FakeProvider:
    def __init__(self, reply=""):
        self.reply = reply

    def chat(self, messages, **kwargs):
        return ModelResponse(content=self.reply, tool_calls=[], model="fake")


def fail(*args, **kwargs):
    raise AssertionError("a test tried to act on the real computer")


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "notify_desktop", lambda title, body: True)
    db = tmp_path / "a.db"
    session = cli.ChatSession.__new__(cli.ChatSession)
    session.memory_store = SQLiteMemoryStore(db)
    session.session_id = session.memory_store.create_session().id
    session.diary = Diary(db, FakeProvider(), "m")
    session.tasks = TaskStore(db)
    session.settings = None
    session.agent = None  # anything reaching the model would fail the test
    session.laptop = Laptop(scripts_file=tmp_path / "none.json", launcher=fail, runner=fail)
    return session


def say(chat, capsys, text):
    chat.handle(text)
    return capsys.readouterr().out.strip()


def test_plain_english_tasks(chat, capsys):
    out = say(chat, capsys, "Remind me at 5 pm to email my supervisor")
    assert out.startswith("assistant> Reminder set: #1 Email my supervisor (due ")
    assert say(chat, capsys, "add task: rerun the simulation by friday").startswith(
        "assistant> Added task #2 Rerun the simulation (due ")
    assert say(chat, capsys, "please add buy milk to my todo list").startswith("assistant> Added task #3 Buy milk")
    assert "Rerun the simulation" in say(chat, capsys, "show my tasks")
    assert "Do this now:" in say(chat, capsys, "What should I do now?")
    assert "#2 Rerun the simulation as done" in say(chat, capsys, "I finished the simulation")
    assert say(chat, capsys, "remind me to stretch").startswith("assistant> When should I remind you to stretch?")
    assert say(chat, capsys, "good morning").startswith("assistant> Good ")
    # These are saved like normal chat, so the diary sees them.
    messages = chat.memory_store.get_recent_messages(chat.session_id, 50)
    assert messages[1].content.startswith("Reminder set: #1")


def test_unknown_finished_thing_goes_to_the_model(chat):
    assert chat._task_language("I finished the marathon yesterday") is None
    assert chat._task_language("what is the capital of France?") is None


def test_task_commands(chat, capsys):
    assert "Added task #1 Write report (high priority, due " in say(chat, capsys, "/task write report tomorrow !")
    assert "Reminder set: #2 Tea" in say(chat, capsys, "/remind in 10 minutes tea")
    assert "When should I remind you" in say(chat, capsys, "/remind tea")
    assert "Done: #1 Write report." in say(chat, capsys, "/done 1")
    assert "No open task #9." in say(chat, capsys, "/done 9")
    assert "Removed: #2 Tea." in say(chat, capsys, "/drop #2")
    assert "Reopened #1 Write report." in say(chat, capsys, "/reopen 1")
    assert "#1 Write report" in say(chat, capsys, "/tasks")
    assert "Do this now: Write report" in say(chat, capsys, "/next")
    assert "Start with: Write report" in say(chat, capsys, "/today")


def test_due_reminder_shown_before_the_answer(chat, capsys):
    chat.tasks.add("Stretch", remind_at=datetime.now() - timedelta(minutes=1))
    out = say(chat, capsys, "/tasks")
    assert out.startswith("⏰ Reminder: Stretch (#1; /done 1 when finished)")
    assert "⏰" not in say(chat, capsys, "/tasks")


def test_briefing_once_a_day_at_startup(chat, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_print_pending_files", lambda service: None)
    chat.notes_folder = chat.ingestion_service = None
    chat.startup_messages()
    assert "Your task list is empty." in capsys.readouterr().out
    chat.startup_messages()
    assert "task list" not in capsys.readouterr().out


def test_background_has_diary_and_tasks(chat):
    chat.tasks.add("Finish chapter 3")
    assert "<open_tasks" in chat.background_for("hello")


# -- tasks noticed in chats ---------------------------------------------------------

REPLY = """SUMMARY:
- Worked on the simulation.

REMEMBER:
- I need to rerun the simulation with the new data by Friday

TASKS:
- Rerun the simulation with the new data by Friday
- Book a flight to Mars
- none"""


def test_diary_suggests_tasks_the_user_mentioned(tmp_path, chat, capsys):
    db = tmp_path / "a.db"
    store = chat.memory_store
    diary = Diary(db, FakeProvider(REPLY), "m")
    chat.diary = diary
    session = chat.session_id
    said = "2026-12-14T09:00:00+00:00"  # a Monday
    for i in range(4):
        store.add_message(session, "user" if i % 2 == 0 else "assistant",
                          "I need to rerun the simulation with the new data by friday")
    store._conn.execute("UPDATE messages SET timestamp = ?", (said,))
    store._conn.commit()
    diary.write_pending()
    # The flight was never mentioned by the user; the to-do isn't a fact to remember.
    [task] = diary.suggestions()
    assert (task.kind, task.content) == ("task", "Rerun the simulation with the new data")
    assert task.due_date == "2026-12-18"  # the Friday after it was said
    assert "Add to your tasks? You mentioned:" in format_suggestions([task])
    chat.handle(f"/keep {task.id}")
    assert "Added task #1 Rerun the simulation with the new data (" in capsys.readouterr().out
    assert chat.tasks.open_tasks()[0].source == "diary"
    # Not suggested again once it's a task.
    diary._save_task_suggestions(1, ["Rerun the simulation with the new data"], said)
    assert diary.suggestions() == []


def test_old_suggestion_table_is_upgraded(tmp_path):
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE memory_suggestions (id INTEGER PRIMARY KEY, created_at TEXT, entry_id INTEGER, "
                 "content TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending')")
    conn.execute("INSERT INTO memory_suggestions (created_at, content) VALUES ('x', 'My name is Arjun.')")
    conn.commit()
    SQLiteMemoryStore(db)
    [old] = Diary(db, FakeProvider(), "m").suggestions()
    assert (old.kind, old.content) == ("memory", "My name is Arjun.")


# -- reminders while the chat is closed ---------------------------------------------

def test_background_check_notifies(tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(reminders, "notify_desktop", lambda title, body: shown.append(body) or True)
    store = TaskStore(tmp_path / "a.db")
    store.add("Email supervisor", remind_at=datetime.now() - timedelta(minutes=1))
    store.add("Later", remind_at=datetime.now() + timedelta(hours=1))
    assert reminders.check(str(tmp_path / "a.db")) == 1
    assert shown == ["Reminder: Email supervisor"]
    assert reminders.check(str(tmp_path / "a.db")) == 0


def test_timer_install_and_uninstall(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(reminders, "_systemctl", lambda *args: calls.append(args) or True)
    assert reminders.install()
    folder = tmp_path / "systemd" / "user"
    service = (folder / "jarvis-reminders.service").read_text()
    assert f"WorkingDirectory={reminders.PROJECT_DIR}" in service and "-m app.reminders" in service
    assert "OnCalendar=*-*-* *:*:00" in (folder / "jarvis-reminders.timer").read_text()
    assert ("enable", "--now", "jarvis-reminders.timer") in calls
    reminders.uninstall()
    assert not any(folder.iterdir())
    assert "Reminders are on" in capsys.readouterr().out


class SlowProvider:
    """A model that answers only when the test lets it."""

    def __init__(self):
        self.go = threading.Event()
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        assert self.go.wait(5), "the test never let the model answer"
        return ModelResponse(content="SUMMARY:\n- Talked about the report.", tool_calls=[], model="fake")


def test_window_opens_while_a_slow_diary_is_written(chat, capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "_print_pending_files", lambda service: None)
    chat.notes_folder = chat.ingestion_service = None
    for i in range(4):
        chat.memory_store.add_message(chat.session_id, "user" if i % 2 == 0 else "assistant", f"line {i}")
    slow = SlowProvider()
    chat.diary = Diary(tmp_path / "a.db", slow, "m")
    monkeypatch.setattr(chat, "_new_diary", lambda: Diary(tmp_path / "a.db", slow, "m"))

    started = monotonic()
    chat.startup_messages(diary_in_background=True)  # must not wait for the model
    assert monotonic() - started < 2
    assert "Your task list is empty." in capsys.readouterr().out
    assert chat.diary.pending_count() == 4

    threading.Timer(0.3, slow.go.set).start()
    chat.finish()  # waits for the background run instead of writing a second entry
    assert "Waiting for the diary from last time to finish..." in capsys.readouterr().out
    assert chat.diary.pending_count() == 0
    assert len(chat.diary.recent(5)) == 1
    assert slow.calls == 1


def test_background_diary_failure_is_only_logged(chat, monkeypatch, caplog):
    def broken():
        raise RuntimeError("model server down")
    monkeypatch.setattr(chat, "_new_diary", broken)
    chat.update_diary_in_background().join(5)
    assert "model server down" in caplog.text
