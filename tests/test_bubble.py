"""The bubble without GTK (step 4): the controller with a fake view, client
and capture, and the HTTP client against a fake urlopen. Nothing here
touches the real screen, desktop or server."""

import io
import json
import urllib.error

import pytest

from app.bubble import controller as controller_module
from app.bubble.client import NOT_RUNNING, ClientError, JarvisClient
from app.bubble.controller import SCREEN_OFF, BubbleController
from app.screen import capture as capture_module
from app.screen.capture import CaptureCancelled, CaptureError, CaptureNotAllowed, HeldShot, ScreenAccess
from tests.test_screen_ask import jpeg, png


@pytest.fixture(autouse=True)
def no_real_desktop(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a test tried to use the real desktop")
    monkeypatch.setattr(capture_module, "portal_screenshot", refuse)
    monkeypatch.setattr(capture_module, "gdk_scale", refuse)
    monkeypatch.setattr(controller_module, "default_access", refuse)


class FakeView:
    def __init__(self):
        self.messages = []
        self.status = []
        self.holding = []

    def show_message(self, kind, text):
        self.messages.append((kind, text))

    def set_status(self, text):
        self.status.append(text)

    def set_holding(self, holding):
        self.holding.append(holding)


class FakeClient:
    def __init__(self, enabled=True, capture="quick"):
        self.status = {"enabled": enabled, "model": "qwen2.5vl:7b", "max_side": 1280,
                       "max_image_bytes": 4 * 1024 * 1024, "capture": capture}
        self.asked = []
        self.sent = []
        self.released = 0
        self.reply = {"answer": "It's a ZeroDivisionError.", "note": ""}
        self.fail = None
        self.reminders = ""

    def _maybe_fail(self):
        if self.fail:
            raise ClientError(self.fail)

    def screen_status(self):
        self._maybe_fail()
        return dict(self.status)

    def ping(self):
        self._maybe_fail()
        return {"ok": True, "reminders": self.reminders}

    def send(self, text):
        self._maybe_fail()
        self.sent.append(text)
        return f"echo {text}"

    def ask_screen(self, question, image, history):
        self._maybe_fail()
        self.asked.append((question, image, history))
        return self.reply

    def release(self):
        self.released += 1


class FakeCapturer:
    def __init__(self, result=None):
        self.result = result if result is not None else png(2560, 1440)
        self.calls = 0

    def capture(self):
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make(client=None, capturer=None, scaled=None):
    client = client or FakeClient()
    capturer = capturer or FakeCapturer()
    view = FakeView()
    clock = Clock()
    modes = []

    def make_access(interactive):
        modes.append(interactive)
        return ScreenAccess(capturer)

    small = scaled if scaled is not None else jpeg(1280, 720)
    c = BubbleController(client, view, make_access=make_access, scaler=lambda data, side: small,
                         held=HeldShot(180, clock))
    return c, client, capturer, view, clock, modes


# --- screenshots happen only when asked -------------------------------------------

def test_nothing_is_captured_without_a_request():
    c, client, capturer, view, clock, _ = make()
    c.ask("hello")
    for _ in range(20):
        clock.t += 15
        c.tick()
    c.discard()
    c.close()
    assert capturer.calls == 0


def test_take_screenshot_holds_it_and_questions_go_to_the_screen_helper():
    c, client, capturer, view, clock, modes = make()
    assert c.take_screenshot() is True
    assert capturer.calls == 1 and modes == [False] and view.holding == [True]
    c.ask("what error is this?")
    question, image, history = client.asked[0]
    assert question == "what error is this?" and image and history == []
    assert ("jarvis", "It's a ZeroDivisionError.") in view.messages
    c.ask("how do I fix it?")
    assert client.asked[1][2] == [{"question": "what error is this?", "answer": "It's a ZeroDivisionError."}]
    assert client.sent == []


def test_pick_mode_comes_from_the_server_settings():
    c, *_, modes = make(FakeClient(capture="pick"))
    c.take_screenshot()
    assert modes == [True]


def test_without_a_screenshot_the_bubble_is_a_normal_chat():
    c, client, *_ = make()
    c.ask("what's on my list today?")
    assert client.sent == ["what's on my list today?"] and client.asked == []


def test_screen_off_means_no_capture_and_a_clear_message():
    c, client, capturer, view, *_ = make(FakeClient(enabled=False))
    assert c.take_screenshot() is False
    assert capturer.calls == 0
    assert ("info", SCREEN_OFF) in view.messages
    assert c.screen_enabled() is False


def test_server_down_is_explained_and_nothing_is_captured():
    client = FakeClient()
    client.fail = NOT_RUNNING
    c, _, capturer, view, *_ = make(client)
    assert c.take_screenshot() is False
    assert capturer.calls == 0 and ("info", NOT_RUNNING) in view.messages
    c.ask("hi")
    assert ("error", NOT_RUNNING) in view.messages


@pytest.mark.parametrize("problem,kind,text", [
    (CaptureCancelled("Screenshot cancelled."), "info", "Screenshot cancelled."),
    (CaptureError("The desktop refused the screenshot."), "error", "The desktop refused the screenshot."),
    (RuntimeError("D-Bus exploded"), "error", "Couldn't take the screenshot: D-Bus exploded"),
])
def test_capture_problems_become_messages(problem, kind, text):
    c, client, _, view, *_ = make(capturer=FakeCapturer(problem))
    assert c.take_screenshot() is False
    assert (kind, text) in view.messages
    assert view.holding == []
    c.ask("what now?")
    assert client.asked == []  # nothing is held


def test_an_image_still_too_big_after_scaling_is_refused():
    c, client, _, view, *_ = make(scaled=png(4000, 3000))
    assert c.take_screenshot() is False
    assert view.messages[-1][0] == "error" and "at most 1280" in view.messages[-1][1]


def test_the_gate_only_lets_user_captures_through():
    access = ScreenAccess(FakeCapturer())
    with pytest.raises(CaptureNotAllowed):
        access.request("watch")


# --- forgetting the screenshot -----------------------------------------------------

def test_discard_forgets_and_frees_the_gpu_once():
    c, client, _, view, *_ = make()
    c.take_screenshot()
    c.ask("what is this?")
    c.discard()
    assert view.holding == [True, False] and client.released == 1
    c.ask("and now?")
    assert client.sent == ["and now?"]  # no screenshot any more
    c.discard()
    assert client.released == 1


def test_no_release_when_the_vision_model_was_never_used():
    c, client, *_ = make()
    c.take_screenshot()
    c.close()
    assert client.released == 0


def test_expired_screenshot_is_dropped_by_the_timer():
    c, client, _, view, clock, _ = make()
    c.take_screenshot()
    c.ask("what is this?")
    clock.t += 181
    c.tick()
    assert view.holding == [True, False] and client.released == 1
    assert "expired" in view.status[-1]


def test_expired_screenshot_noticed_when_asking():
    c, client, _, view, clock, _ = make()
    c.take_screenshot()
    clock.t += 200
    c.ask("what is this?")
    assert client.asked == [] and client.sent == ["what is this?"]
    assert any("expired" in text for kind, text in view.messages)


def test_a_new_screenshot_starts_a_new_conversation():
    c, client, *_ = make()
    c.take_screenshot()
    c.ask("q1")
    c.take_screenshot()
    c.ask("q2")
    assert client.asked[1][2] == []


# --- answers, notes, reminders --------------------------------------------------------

def test_server_errors_and_notes_are_shown():
    c, client, _, view, *_ = make()
    c.take_screenshot()
    client.reply = {"error": "The vision model qwen2.5vl:7b isn't installed."}
    c.ask("what?")
    assert ("error", "The vision model qwen2.5vl:7b isn't installed.") in view.messages
    client.reply = {"answer": "A form.", "note": "The GPU was busy"}
    c.ask("what?")
    assert ("info", "The GPU was busy") in view.messages
    assert client.asked[-1][2] == []  # the failed question isn't a follow-up


def test_tick_shows_reminders_and_survives_a_dead_server():
    c, client, _, view, *_ = make()
    client.reminders = "⏰ Reminder: call mom"
    c.tick()
    assert ("info", "⏰ Reminder: call mom") in view.messages
    client.fail = NOT_RUNNING
    c.tick()  # no exception


def test_empty_questions_are_ignored():
    c, client, _, view, *_ = make()
    c.ask("   ")
    assert view.messages == [] and client.sent == []


# --- the HTTP client ------------------------------------------------------------------

class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_client_sends_json_to_the_local_server():
    seen = []

    def urlopen(req, timeout):
        seen.append((req.get_method(), req.full_url, req.data, req.get_header("Content-type"), timeout))
        return FakeResponse(json.dumps({"answer": "ok"}).encode())

    client = JarvisClient("http://127.0.0.1:8765", urlopen=urlopen)
    assert client.ask_screen("q", "aW1n", []) == {"answer": "ok"}
    method, url, data, ctype, timeout = seen[0]
    assert (method, url, ctype) == ("POST", "http://127.0.0.1:8765/api/screen/ask", "application/json")
    assert json.loads(data) == {"question": "q", "image": "aW1n", "history": []}
    assert timeout >= 60


def test_client_errors_are_friendly():
    def refused(req, timeout):
        raise urllib.error.URLError(ConnectionRefusedError(111, "refused"))
    with pytest.raises(ClientError, match="isn't running"):
        JarvisClient(urlopen=refused).ping()

    def too_big(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 413, "too big", {}, io.BytesIO(b'{"error": "The screenshot is too big."}'))
    with pytest.raises(ClientError, match="too big"):
        JarvisClient(urlopen=too_big).ask_screen("q", "x", [])

    def junk(req, timeout):
        return FakeResponse(b"<html>")
    with pytest.raises(ClientError, match="can't read"):
        JarvisClient(urlopen=junk).ping()


def test_bubble_modules_import_without_the_venv_packages():
    """The bubble runs under the system python: client and controller use the
    standard library and app.screen only (no requests, dotenv, numpy...)."""
    import os
    import subprocess
    import sys
    code = ("import builtins\n"
            "real = builtins.__import__\n"
            "blocked = ('requests', 'dotenv', 'numpy', 'faiss', 'sentence_transformers', 'gi', 'app.core', 'app.models')\n"
            "def guard(name, *a, **k):\n"
            "    if name.startswith(blocked):\n"
            "        raise ImportError(name + ' imported by the bubble')\n"
            "    return real(name, *a, **k)\n"
            "builtins.__import__ = guard\n"
            "import app.bubble.client, app.bubble.controller, app.bubble.shortcut\n"
            "print('ok')\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=os.path.dirname(os.path.dirname(__file__)))
    assert out.stdout.strip() == "ok", out.stderr
