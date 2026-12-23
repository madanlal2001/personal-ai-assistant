import http.client
import json
import sys
import threading
from types import SimpleNamespace

import pytest

from app.web import ChatServer, clean_output


class FakeChat:
    def __init__(self):
        self.seen = []
        self.session_id = "s1"
        self.settings = SimpleNamespace(ollama_model="fake-model")
        self.memory_store = SimpleNamespace(get_recent_messages=lambda sid, n: [
            SimpleNamespace(role="user", content="hi"), SimpleNamespace(role="assistant", content="hello")])

        self.due = []

    def startup_messages(self, diary_in_background=False):
        print("Not indexed yet, or changed: a.pdf.")

    def show_due_reminders(self):
        for text in self.due:
            print(text)
        self.due = []

    def handle(self, text):
        self.seen.append(text)
        if text == "boom":
            raise RuntimeError("model crashed")
        print(f"assistant> echo {text}")
        print("  (error: detail)", file=sys.stderr)


@pytest.fixture
def server():
    chat = FakeChat()
    srv = ChatServer(0, chat)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def request(srv, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
    h = {"Host": f"127.0.0.1:{srv.port}"}
    if body is not None:
        h["Content-Type"] = "application/json"
    h.update(headers or {})
    conn.request(method, path, body=None if body is None else json.dumps(body), headers=h)
    r = conn.getresponse()
    data = r.read()
    conn.close()
    return r.status, data


def test_listens_only_on_this_computer(server):
    assert server.server_address[0] == "127.0.0.1"


def test_page_history_and_startup_notice(server):
    status, page = request(server, "GET", "/")
    assert status == 200 and b"<title>Jarvis</title>" in page
    status, data = request(server, "GET", "/api/history")
    data = json.loads(data)
    assert [m["content"] for m in data["messages"]] == ["hi", "hello"]
    assert data["startup"] == "Not indexed yet, or changed: a.pdf."
    assert data["model"] == "fake-model"


def test_send_returns_printed_answer_without_prefix(server):
    status, data = request(server, "POST", "/api/send", {"text": "  /notes  "})
    assert status == 200
    assert json.loads(data)["output"] == "echo /notes\n  (error: detail)"
    assert server.chat.seen == ["/notes"]


def test_exit_is_not_passed_on_and_errors_are_shown(server):
    assert "Close this window" in json.loads(request(server, "POST", "/api/send", {"text": "/exit"})[1])["output"]
    assert json.loads(request(server, "POST", "/api/send", {"text": "boom"})[1])["output"] == \
        "Something went wrong: model crashed"
    assert server.chat.seen == ["boom"]


@pytest.mark.parametrize("headers", [
    {"Host": "evil.example:8765"},  # DNS rebinding
    {"Origin": "http://evil.example"},  # another website
    {"Content-Type": "text/plain"},  # form-style cross-site post
])
def test_requests_from_other_sites_are_refused(server, headers):
    status, _ = request(server, "POST", "/api/send", {"text": "/memory delete 1"}, headers)
    assert status == 403
    assert server.chat.seen == []


def test_other_site_cannot_read_history(server):
    assert request(server, "GET", "/api/history", headers={"Host": "attacker.test"})[0] == 403


def test_empty_and_oversized_messages_rejected(server):
    assert request(server, "POST", "/api/send", {"text": "  "})[0] == 400
    assert request(server, "POST", "/api/send", {"text": "x" * 20_001})[0] == 413
    assert server.chat.seen == []


def test_idle_shutdown_waits_for_running_answers(server, monkeypatch):
    monkeypatch.setattr("app.web.IDLE_SHUTDOWN_SECONDS", -1)
    assert server.idle_too_long()
    server.busy = 1
    assert not server.idle_too_long()


def test_clean_output():
    assert clean_output("assistant> one\nassistant> two\n") == "one\ntwo"


def test_single_instance_lock(tmp_path, monkeypatch):
    import subprocess
    monkeypatch.chdir(tmp_path)
    from app import main
    monkeypatch.setattr(main, "_instance_lock", None)
    assert main.claim_single_instance()
    other = subprocess.run([sys.executable, "-c", "from app.main import claim_single_instance as c; print(c())"],
                           capture_output=True, text=True, cwd=tmp_path,
                           env={"PYTHONPATH": str(__import__("pathlib").Path(main.__file__).parents[1])})
    assert other.stdout.strip() == "False"
    main._instance_lock.close()


def test_ping_delivers_due_reminders_once(server):
    server.chat.due = ["⏰ Reminder: email my supervisor"]
    status, data = request(server, "GET", "/api/ping")
    assert status == 200 and json.loads(data)["reminders"] == "⏰ Reminder: email my supervisor"
    assert json.loads(request(server, "GET", "/api/ping")[1])["reminders"] == ""
