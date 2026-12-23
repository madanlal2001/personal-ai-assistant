"""Laptop control. Nothing here touches the real computer: programs are
started through a fake launcher and commands through a fake runner."""

import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from app import laptop as laptop_module
from app import main as cli
from app.context.local import LocalContextManager
from app.laptop import (
    App,
    Laptop,
    LaptopTool,
    find_paths,
    gpu_status,
    handle_laptop_language,
    installed_apps,
    match_apps,
    safe_to_open,
    set_volume,
)
from app.memory.sqlite_store import SQLiteMemoryStore
from app.tasks import TaskStore


class Recorder:
    """Stands in for the launcher and the runner; remembers every command."""

    def __init__(self, stdout=""):
        self.commands = []
        self.stdout = stdout

    def launch(self, command, **kwargs):
        self.commands.append(command)

    def run(self, command, **kwargs):
        self.commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=self.stdout, stderr="")


APPS = [App("google-chrome", "Google Chrome", "Web Browser", "browser;internet;"),
        App("org.gnome.Nautilus", "Files", "File Manager", "folder;manager;"),
        App("org.gnome.Terminal", "Terminal", "", "shell;prompt;"),
        App("code", "Visual Studio Code", "Text Editor", "vscode;")]


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "Downloads").mkdir(parents=True)
    (home / "projects" / "thesis").mkdir(parents=True)
    (home / "projects" / "thesis" / "chapter3.md").write_text("draft")
    (home / ".ssh").mkdir()
    (home / ".ssh" / "id_ed25519").write_text("secret")
    (home / "notes.md").write_text("hi")
    script = home / "run.sh"
    script.write_text("echo hi")
    script.chmod(0o755)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(laptop_module, "user_folders", lambda: {"home": home, "downloads": home / "Downloads"})
    return home


@pytest.fixture
def rec():
    return Recorder(stdout="Volume: 0.30")


@pytest.fixture
def lap(home, rec, tmp_path):
    lap = Laptop(scripts_file=tmp_path / "scripts.json", gpu_host="gpubox", log_dir=tmp_path / "logs",
                 launcher=rec.launch, runner=rec.run)
    lap._apps = APPS
    return lap


def test_reads_desktop_entries(tmp_path):
    (tmp_path / "a.desktop").write_text("[Desktop Entry]\nType=Application\nName=Alpha\nExec=alpha\n")
    (tmp_path / "hidden.desktop").write_text("[Desktop Entry]\nType=Application\nName=H\nExec=h\nNoDisplay=true\n")
    (tmp_path / "link.desktop").write_text("[Desktop Entry]\nType=Link\nName=L\nURL=x\n")
    assert [a.name for a in installed_apps([tmp_path])] == ["Alpha"]


def test_app_names():
    assert [a.name for a in match_apps("chrome", APPS)] == ["Google Chrome"]
    assert [a.name for a in match_apps("vs code", APPS)] == ["Visual Studio Code"]
    assert [a.name for a in match_apps("browser", APPS)] == ["Google Chrome"]
    assert match_apps("photoshop", APPS) == []


def test_only_safe_paths_open(home):
    assert safe_to_open(home / "notes.md", home) is None
    assert safe_to_open(home / "Downloads", home) is None
    assert "hidden" in safe_to_open(home / ".ssh" / "id_ed25519", home)
    assert "program or script" in safe_to_open(home / "run.sh", home)
    assert "inside your home folder" in safe_to_open(Path("/etc/passwd"), home)
    assert "doesn't exist" in safe_to_open(home / "nope.txt", home)


def test_file_search_skips_hidden_folders(home):
    assert find_paths("chapter3", home) == [home / "projects" / "thesis" / "chapter3.md"]
    assert find_paths("id_ed25519", home) == []
    assert find_paths("thes", home, exact_only=True) == []


@pytest.mark.parametrize("text, reply, command", [
    ("open chrome", "Opened Google Chrome.", ["gtk-launch", "google-chrome"]),
    ("Jarvis, please launch vs code", "Opened Visual Studio Code.", ["gtk-launch", "code"]),
    ("start the terminal", "Opened Terminal.", ["gtk-launch", "org.gnome.Terminal"]),
    ("open youtube", "Opened https://www.youtube.com.", ["xdg-open", "https://www.youtube.com"]),
    ("go to arxiv.org", "Opened https://arxiv.org.", ["xdg-open", "https://arxiv.org"]),
    ("open my downloads folder", "Opened the folder ~/Downloads.", None),
    ("open the thesis folder", "Opened the folder ~/projects/thesis.", None),
    ("open chapter3.md", "Opened the file ~/projects/thesis/chapter3.md.", None),
    ("search youtube for lofi music", 'Searching Youtube for "lofi music".',
     ["xdg-open", "https://www.youtube.com/results?search_query=lofi+music"]),
    ("play arijit singh on youtube", 'Searching Youtube for "arijit singh".', None),
    ("volume 30", "Volume is now 30%.", None),
    ("lock my screen", "Screen locked.", ["loginctl", "lock-session"]),
])
def test_plain_english(lap, rec, text, reply, command):
    assert handle_laptop_language(text, lap) == reply
    if command:
        assert command in rec.commands


@pytest.mark.parametrize("text", [
    "start a new chat", "find the derivative of x^2", "where is the meeting?", "show me how to code",
    "open a discussion about AI with me later today", "what is the capital of France?", "run a marathon",
])
def test_ordinary_sentences_go_to_the_model(lap, rec, text):
    assert handle_laptop_language(text, lap) is None
    assert rec.commands == []


def test_refuses_unsafe_things(lap, rec):
    assert "couldn't find" in handle_laptop_language("open .ssh", lap)
    assert "won't open ~/.ssh/id_ed25519" in lap.open_path(Path("~/.ssh/id_ed25519"))[1]
    assert "won't open ~/run.sh" in lap.open_path(Path("~/run.sh"))[1]
    assert "doesn't look like a website" in lap.open_website("javascript:alert(1)")[1]
    assert "doesn't look like a website" in lap.open_website("file:///etc/passwd")[1]
    assert rec.commands == []


def test_find_files(lap):
    assert handle_laptop_language("where is my chapter3 file?", lap) == "Found:\n  ~/projects/thesis/chapter3.md"


def test_volume_commands(rec):
    set_volume("up", rec.run)
    set_volume("mute", rec.run)
    assert "0 to 100" in set_volume("loud", rec.run)
    assert ["wpctl", "set-volume", "-l", "1.0", "@DEFAULT_AUDIO_SINK@", "10%+"] in rec.commands
    assert ["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "1"] in rec.commands


def test_gpu_status_reads_and_names_users():
    rec = Recorder(stdout="NVIDIA GeForce RTX 2080 Ti, 87, 9216, 11264, 71\n---\nalex ollama 5120\npriya python 3072\n")
    text = gpu_status("gpubox", rec.run)
    assert text == ("GPU on gpubox:\n  NVIDIA GeForce RTX 2080 Ti: 87% busy, memory 9.0 of 11.0 GB, 71°C\n"
                    "  In use by:\n    alex (ollama, 5.0 GB)\n    priya (python, 3.0 GB)")
    command = rec.commands[0]
    assert command[:5] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"] and command[5] == "gpubox"
    assert "No programs are using it." in gpu_status("gpubox", Recorder(stdout="GPU, 0, 1, 2, 30\n---\n").run)
    assert "No GPU machine is set" in gpu_status("")


def test_gpu_machine_can_be_asked_about_by_name(lap, rec):
    rec.stdout = "GPU, 0, 1, 2, 30\n---\n"
    for text in ("is gpubox busy?", "gpubox status", "who is using gpubox?", "is the GPU free?"):
        assert handle_laptop_language(text, lap).startswith("GPU on gpubox:"), text
    assert handle_laptop_language("is otherbox busy?", lap) is None


# -- scripts need a yes from the user ---------------------------------------------------

def write_scripts(lap, home, **extra):
    lap.scripts_file.write_text(json.dumps({
        "backup": {"command": "echo backed up", "about": "back up my thesis"},
        "screening": {"command": "python screen.py", "folder": str(home), "background": True},
        **extra,
    }))


def test_script_runs_only_after_yes(lap, home, rec):
    write_scripts(lap, home)
    assert handle_laptop_language("run backup", lap) == 'Should I run the script "backup" (echo backed up)? Reply yes or no.'
    assert rec.commands == []
    assert lap.answer_pending("yes").startswith('Ran "backup": finished')
    assert rec.commands == [["echo", "backed", "up"]]
    assert lap.answer_pending("yes") is None  # nothing waiting any more


def test_no_or_anything_else_cancels(lap, home, rec):
    write_scripts(lap, home)
    lap.ask_to_run("backup")
    assert lap.answer_pending("no") == 'OK, I won\'t run the script "backup" (echo backed up).'
    lap.ask_to_run("backup")
    assert lap.answer_pending("what's the weather?") == ""
    assert lap.answer_pending("yes") is None
    assert rec.commands == []


def test_late_yes_is_refused(lap, home, rec, monkeypatch):
    write_scripts(lap, home)
    lap.ask_to_run("backup")
    lap.pending.created -= laptop_module.CONFIRM_SECONDS + 1
    assert "timed out" in lap.answer_pending("yes")
    assert rec.commands == []


def test_unknown_script_and_background_script(lap, home, rec):
    assert "No scripts set up yet" in lap.format_scripts()
    write_scripts(lap, home)
    assert handle_laptop_language("run rm -rf", lap) is None  # not a listed script: the model answers
    assert 'There\'s no script called "deploy"' in lap.ask_to_run("deploy")
    lap.ask_to_run("screening")
    assert "in the background" in lap.answer_pending("yes")
    assert rec.commands == [["python", "screen.py"]]
    assert "screening: python screen.py (runs in the background)" in lap.format_scripts()


def test_model_tool_cannot_run_a_script_by_itself(lap, home, rec):
    write_scripts(lap, home)
    tool = LaptopTool(lap)
    result = tool.execute({"action": "run_script", "target": "backup"})
    assert result.success and "Not run yet" in result.output and "Don't say it ran" in result.output
    assert rec.commands == []
    assert tool.execute({"action": "open_app", "target": "chrome"}).output == "Opened Google Chrome."
    assert not tool.execute({"action": "open_app"}).success
    assert not tool.execute({"action": "delete_everything"}).success


def test_tool_offered_only_for_computer_requests():
    tools = [LaptopTool(Laptop(launcher=print, runner=print))]
    select = LocalContextManager().select_tools
    assert [t.name for t in select(user_request="open my thesis folder", available_tools=tools)] == ["laptop"]
    from app.tools.builtin.python_tool import PythonTool
    tools.append(PythonTool())
    names = [t.name for t in select(user_request="calculate 2 + 2", available_tools=tools)]
    assert names == ["python_analysis"]


# -- in the chat -------------------------------------------------------------------------

@pytest.fixture
def chat(tmp_path, lap, monkeypatch):
    monkeypatch.setattr(cli, "notify_desktop", lambda title, body: True)
    db = tmp_path / "a.db"
    session = cli.ChatSession.__new__(cli.ChatSession)
    session.memory_store = SQLiteMemoryStore(db)
    session.session_id = session.memory_store.create_session().id
    session.tasks = TaskStore(db)
    session.laptop = lap
    session.settings = None
    session.agent = None
    return session


def test_chat_confirms_scripts_from_the_users_reply(chat, lap, home, rec, capsys):
    write_scripts(lap, home)
    chat.handle("run backup")
    assert "Should I run the script" in capsys.readouterr().out
    chat.handle("yes")
    assert 'Ran "backup": finished' in capsys.readouterr().out
    saved = [m.content for m in chat.memory_store.get_recent_messages(chat.session_id, 10)]
    assert saved[0] == "run backup" and saved[2] == "yes" and saved[3].startswith('Ran "backup"')


def test_chat_open_and_scripts_command(chat, lap, home, rec, capsys):
    chat.handle("open chrome")
    assert "Opened Google Chrome." in capsys.readouterr().out
    chat.handle("/scripts")
    assert "No scripts set up yet" in capsys.readouterr().out
