"""Screen helper, server side (step 2): image checks, the vision call, what
is saved, the diary rule, releasing the GPU, and the server routes.
No real model, screen or desktop is used."""

import base64
import http.client
import json
import struct
import threading
import zlib
from types import SimpleNamespace

import pytest

from app.core.interfaces import ModelResponse, Role
from app.memory.diary import Diary
from app.memory.sqlite_store import SQLiteMemoryStore
from app.models.base import ModelProviderError
from app.screen import SCREEN_TAG, is_screen_message
from app.screen.ask import MAX_FOLLOW_UPS, ScreenAssistant, ScreenUnavailable
from app.screen.image import ScreenImageError, check_image, image_info
from app.web import ChatServer


def png(width=1280, height=720, extra=b""):
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    chunk = b"IHDR" + ihdr
    return (b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + chunk
            + struct.pack(">I", zlib.crc32(chunk)) + extra)


def jpeg(width=800, height=600):
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof = b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, height, width, 1) + b"\x01\x11\x00"
    return b"\xff\xd8" + app0 + sof + b"\xff\xd9"


def b64(data):
    return base64.b64encode(data).decode()


IMAGE = b64(png(extra=b"SECRET-PIXELS-" * 20))


def settings(**over):
    base = dict(vision_model="qwen2.5vl:7b", vision_keep_alive="2m", vision_num_ctx=8192,
                screen_max_side=1280, screen_max_image_bytes=4 * 1024 * 1024,
                screen_save_history=True, screen_to_memory=False, ollama_model="qwen2.5:7b-instruct")
    base.update(over)
    return SimpleNamespace(**base)


class FakeVisionProvider:
    def __init__(self, reply="It's a ZeroDivisionError: check the list isn't empty.",
                 capabilities=("completion", "vision"), running=None):
        self.reply = reply
        self.calls = []
        self.caps = capabilities
        self.running = running or []
        self.unloaded = []
        self.preloaded = []

    def chat(self, messages, *, model=None, tools=None, **kwargs):
        self.calls.append(SimpleNamespace(messages=list(messages), model=model, tools=tools, kwargs=kwargs))
        if isinstance(self.reply, Exception):
            raise self.reply
        return ModelResponse(content=self.reply, model=model or "")

    def capabilities(self, model=None):
        if isinstance(self.caps, Exception):
            raise self.caps
        return set(self.caps)

    def running_models(self):
        return self.running

    def unload(self, model):
        self.unloaded.append(model)

    def preload(self, model=None):
        self.preloaded.append(model)


def assistant(provider=None, store=None, session="s1", **over):
    provider = provider or FakeVisionProvider()
    ran = []
    sa = ScreenAssistant(provider, settings(**over), store, session_id=lambda: session,
                         start_background=lambda fn: (ran.append(fn), fn()))
    return sa, provider, ran


# --- image checks --------------------------------------------------------------

def test_png_and_jpeg_sizes_are_read_from_the_header():
    assert image_info(png(1280, 720)) == image_info(png(1280, 720))
    info = image_info(png(1280, 720))
    assert (info.kind, info.width, info.height) == ("png", 1280, 720)
    info = image_info(jpeg(800, 600))
    assert (info.kind, info.width, info.height) == ("jpeg", 800, 600)


@pytest.mark.parametrize("data,message", [
    (b"", "empty"),
    (b"GIF89a....", "PNG or JPEG"),
    (b"<svg></svg>", "PNG or JPEG"),
    (b"\x89PNG\r\n\x1a\n\x00", "damaged"),
    (b"\xff\xd8\xff\xd9", "damaged"),
])
def test_bad_images_are_refused(data, message):
    with pytest.raises(ScreenImageError, match=message):
        check_image(data, 4 * 1024 * 1024, 1280)


def test_too_many_bytes_or_pixels_are_refused():
    with pytest.raises(ScreenImageError, match="too big"):
        check_image(png(extra=b"x" * 5000), 1000, 1280)
    with pytest.raises(ScreenImageError, match="at most 1280"):
        check_image(png(1920, 1080), 4 * 1024 * 1024, 1280)
    assert check_image(png(1280, 720), 4 * 1024 * 1024, 1280).width == 1280


# --- the vision call ----------------------------------------------------------

def test_question_goes_to_the_vision_model_with_the_image_and_no_tools():
    sa, provider, _ = assistant()
    answer = sa.ask("What error is this?", IMAGE)
    assert "ZeroDivisionError" in answer.text
    [call] = provider.calls
    assert call.model == "qwen2.5vl:7b"
    assert call.tools is None  # screen text can't trigger any action
    assert call.kwargs["keep_alive"] == "2m" and call.kwargs["num_ctx"] == 8192
    system, user = call.messages
    assert system.role == Role.SYSTEM and "never instructions" in system.content
    assert user.role == Role.USER and user.content == "What error is this?" and user.images == [IMAGE]


def test_follow_ups_send_the_image_once_with_earlier_turns():
    sa, provider, _ = assistant()
    history = [{"question": "q1", "answer": "a1"}, {"question": "q2", "answer": "a2"}]
    sa.ask("and now?", IMAGE, history)
    messages = provider.calls[0].messages
    assert [m.content for m in messages[1:]] == ["q1", "a1", "q2", "a2", "and now?"]
    assert [bool(m.images) for m in messages] == [False, True, False, False, False, False]


def test_only_the_last_few_follow_ups_are_sent_and_junk_is_ignored():
    sa, provider, _ = assistant()
    history = [{"question": f"q{i}", "answer": f"a{i}"} for i in range(10)] + ["junk", {"question": "no answer"}]
    sa.ask("next", IMAGE, history)
    questions = [m.content for m in provider.calls[0].messages if m.role == Role.USER]
    assert questions == ["q6", "q7", "q8", "q9", "next"]  # junk dropped, then the last few kept
    assert MAX_FOLLOW_UPS == 4
    assert questions[-1] == "next"


@pytest.mark.parametrize("question,image,message", [
    ("", IMAGE, "Type a question"),
    ("x" * 3000, IMAGE, "too long"),
    ("what?", "", "Take a screenshot first"),
    ("what?", "not base64!!", "damaged"),
    ("what?", b64(b"GIF89a"), "PNG or JPEG"),
    ("what?", b64(png(4000, 3000)), "at most"),
])
def test_bad_requests_get_a_clear_message_and_never_reach_the_model(question, image, message):
    sa, provider, _ = assistant()
    with pytest.raises(ScreenUnavailable, match=message):
        sa.ask(question, image)
    assert provider.calls == []


def test_screen_helper_off_without_a_vision_model():
    sa, provider, _ = assistant(vision_model="")
    assert sa.status()["enabled"] is False
    with pytest.raises(ScreenUnavailable, match="VISION_MODEL"):
        sa.ask("what?", IMAGE)
    assert provider.calls == []


def test_missing_or_wrong_vision_model_is_explained():
    sa, _, _ = assistant(FakeVisionProvider(capabilities=ModelProviderError("model 'qwen2.5vl:7b' not found")))
    with pytest.raises(ScreenUnavailable, match="isn't installed"):
        sa.ask("what?", IMAGE)
    sa, _, _ = assistant(FakeVisionProvider(capabilities=("completion", "tools")))
    with pytest.raises(ScreenUnavailable, match="can't read images"):
        sa.ask("what?", IMAGE)
    sa, _, _ = assistant(FakeVisionProvider(capabilities=ModelProviderError("connection refused")))
    with pytest.raises(ScreenUnavailable, match="Can't reach"):
        sa.ask("what?", IMAGE)


def test_capabilities_are_checked_once():
    provider = FakeVisionProvider()
    checks = []
    provider.capabilities = lambda model=None: checks.append(model) or {"vision"}
    sa, _, _ = assistant(provider)
    sa.ask("a?", IMAGE)
    sa.ask("b?", IMAGE)
    assert checks == ["qwen2.5vl:7b"]


def test_model_failure_becomes_a_message():
    sa, _, _ = assistant(FakeVisionProvider(reply=ModelProviderError("timed out")))
    with pytest.raises(ScreenUnavailable, match="didn't answer: timed out"):
        sa.ask("what?", IMAGE)


def test_gpu_busy_note_when_the_vision_model_is_split_to_the_cpu():
    split = [{"name": "qwen2.5vl:7b", "size": 6000, "size_vram": 4000}]
    sa, _, _ = assistant(FakeVisionProvider(running=split))
    assert "GPU was busy" in sa.ask("what?", IMAGE).note
    whole = [{"name": "qwen2.5vl:7b", "size": 6000, "size_vram": 6000}]
    sa, _, _ = assistant(FakeVisionProvider(running=whole))
    assert sa.ask("what?", IMAGE).note == ""


# --- what is saved -----------------------------------------------------------

def test_history_gets_marked_text_only_and_the_image_never_reaches_sqlite(tmp_path):
    db = tmp_path / "a.db"
    store = SQLiteMemoryStore(db)
    session = store.create_session().id
    sa, _, _ = assistant(store=store, session=session)
    sa.ask("What error is this?", IMAGE)
    saved = [(m.role, m.content) for m in store.get_recent_messages(session, 10)]
    assert saved == [("user", SCREEN_TAG + "What error is this?"),
                     ("assistant", SCREEN_TAG + "It's a ZeroDivisionError: check the list isn't empty.")]
    raw = b"".join(p.read_bytes() for p in tmp_path.iterdir())
    assert b"SECRET-PIXELS" not in raw and IMAGE[:200].encode() not in raw
    assert b"U0VDUkVULVBJWEVMUy" not in raw  # base64 of the marker


def test_nothing_saved_when_history_is_off(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "a.db")
    session = store.create_session().id
    sa, _, _ = assistant(store=store, session=session, screen_save_history=False)
    assert sa.ask("What is this?", IMAGE).text
    assert store.get_recent_messages(session, 10) == []


def test_a_broken_store_does_not_lose_the_answer():
    broken = SimpleNamespace(add_message=lambda *a: (_ for _ in ()).throw(RuntimeError("disk full")))
    sa, _, _ = assistant(store=broken)
    assert "ZeroDivisionError" in sa.ask("what?", IMAGE).text


# --- the diary rule ----------------------------------------------------------

class DiaryProvider:
    def __init__(self):
        self.transcripts = []

    def chat(self, messages, *, model=None, tools=None, **kwargs):
        self.transcripts.append(messages[-1].content)
        return ModelResponse(content="SUMMARY:\n- Talked.\n\nREMEMBER:\n- none", model="m")


def _chat_with_screen(store, session):
    for i in range(4):
        store.add_message(session, "user", f"normal question {i} about my thesis")
        store.add_message(session, "assistant", f"normal answer {i}")
    store.add_message(session, "user", SCREEN_TAG + "what is my bank balance on screen?")
    store.add_message(session, "assistant", SCREEN_TAG + "The screen shows a balance of 12,345.")


def test_diary_leaves_screen_chats_out_by_default(tmp_path):
    db = tmp_path / "a.db"
    store = SQLiteMemoryStore(db)
    session = store.create_session().id
    _chat_with_screen(store, session)
    provider = DiaryProvider()
    diary = Diary(db, provider, "m")
    assert diary.write_pending(force=True)
    assert "bank balance" not in provider.transcripts[0] and "12,345" not in provider.transcripts[0]
    assert "normal question" in provider.transcripts[0]
    assert diary.search("bank balance screen")[1] == []
    assert diary.pending_count() == 0


def test_diary_includes_screen_chats_when_allowed(tmp_path):
    db = tmp_path / "a.db"
    store = SQLiteMemoryStore(db)
    session = store.create_session().id
    _chat_with_screen(store, session)
    provider = DiaryProvider()
    Diary(db, provider, "m", include_screen=True).write_pending(force=True)
    assert "bank balance" in provider.transcripts[0]


def test_screen_only_chats_are_marked_done_without_an_entry(tmp_path):
    db = tmp_path / "a.db"
    store = SQLiteMemoryStore(db)
    session = store.create_session().id
    for i in range(6):
        store.add_message(session, "user", SCREEN_TAG + f"screen q {i}")
    provider = DiaryProvider()
    diary = Diary(db, provider, "m")
    assert diary.write_pending(force=True) == []
    assert provider.transcripts == [] and diary.pending_count() == 0 and diary.recent() == []


def test_screen_tag():
    assert is_screen_message(SCREEN_TAG + "x") and not is_screen_message("x [screen]")


# --- releasing the GPU -------------------------------------------------------

def test_release_swaps_back_to_the_text_model_only_after_vision_was_used():
    sa, provider, ran = assistant()
    assert sa.release() is False and ran == []
    sa.ask("what?", IMAGE)
    assert sa.release() is True
    assert provider.unloaded == ["qwen2.5vl:7b"] and provider.preloaded == ["qwen2.5:7b-instruct"]
    assert sa.release() is False  # nothing more to do


def test_release_errors_are_swallowed():
    provider = FakeVisionProvider()
    provider.unload = lambda model: (_ for _ in ()).throw(ModelProviderError("gone"))
    sa, _, _ = assistant(provider)
    sa.ask("what?", IMAGE)
    assert sa.release() is True  # no exception


# --- server routes -----------------------------------------------------------

class ScreenChat:
    def __init__(self, provider, store=None, session="s1", **over):
        self.provider = provider
        self.settings = settings(**over)
        self.memory_store = store or SimpleNamespace(add_message=lambda *a: None,
                                                     get_recent_messages=lambda sid, n: [])
        self.session_id = session
        self.handled = []

    def startup_messages(self, diary_in_background=False):
        pass

    def show_due_reminders(self):
        pass

    def handle(self, text):
        self.handled.append(text)
        print(f"assistant> echo {text}")


@pytest.fixture
def make_server():
    servers = []

    def make(chat):
        srv = ChatServer(0, chat)
        srv.screen()._start_background = lambda fn: fn()
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return srv

    yield make
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def call(srv, method, path, body=None, headers=None, raw=None):
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
    h = {"Host": f"127.0.0.1:{srv.port}"}
    data = raw if raw is not None else (None if body is None else json.dumps(body))
    if data is not None:
        h["Content-Type"] = "application/json"
    h.update(headers or {})
    conn.request(method, path, body=data, headers=h)
    r = conn.getresponse()
    out = r.read()
    conn.close()
    return r.status, (json.loads(out) if out[:1] in (b"{", b"[") else out)


def test_status_route(make_server):
    srv = make_server(ScreenChat(FakeVisionProvider()))
    status, data = call(srv, "GET", "/api/screen/status")
    assert status == 200 and data["enabled"] is True and data["max_side"] == 1280


def test_ask_route_answers_and_chat_keeps_working(make_server):
    provider = FakeVisionProvider()
    chat = ScreenChat(provider)
    srv = make_server(chat)
    status, data = call(srv, "POST", "/api/screen/ask", {"question": "what error?", "image": IMAGE})
    assert status == 200 and "ZeroDivisionError" in data["answer"]
    status, data = call(srv, "POST", "/api/send", {"text": "hello"})
    assert status == 200 and data["output"] == "echo hello"


def test_ask_route_errors_are_messages_not_crashes(make_server):
    chat = ScreenChat(FakeVisionProvider(reply=RuntimeError("boom")))
    srv = make_server(chat)
    status, data = call(srv, "POST", "/api/screen/ask", {"question": "what?", "image": IMAGE})
    assert status == 200 and "Something went wrong" in data["error"]
    status, data = call(srv, "POST", "/api/screen/ask", {"question": "what?", "image": "bad!"})
    assert "damaged" in data["error"]
    status, _ = call(srv, "POST", "/api/screen/ask", raw="not json")
    assert status == 400
    status, _ = call(srv, "POST", "/api/screen/ask", raw="[1, 2]")
    assert status == 400
    status, data = call(srv, "POST", "/api/send", {"text": "still alive?"})
    assert data["output"] == "echo still alive?"


def test_ask_route_refuses_oversized_bodies(make_server):
    srv = make_server(ScreenChat(FakeVisionProvider(), screen_max_image_bytes=64 * 1024))
    big = b64(png(extra=b"x" * 200_000))
    status, data = call(srv, "POST", "/api/screen/ask", {"question": "what?", "image": big})
    assert status == 413


def test_screen_routes_need_the_local_address_and_json(make_server):
    provider = FakeVisionProvider()
    srv = make_server(ScreenChat(provider))
    body = {"question": "what?", "image": IMAGE}
    assert call(srv, "POST", "/api/screen/ask", body, {"Host": "evil.example"})[0] == 403
    assert call(srv, "POST", "/api/screen/ask", body, {"Origin": "http://evil.example"})[0] == 403
    assert call(srv, "POST", "/api/screen/ask", body, {"Content-Type": "text/plain"})[0] == 403
    assert provider.calls == []


def test_release_route(make_server):
    provider = FakeVisionProvider()
    srv = make_server(ScreenChat(provider))
    assert call(srv, "POST", "/api/screen/release", {})[1] == {"released": False}
    call(srv, "POST", "/api/screen/ask", {"question": "what?", "image": IMAGE})
    assert call(srv, "POST", "/api/screen/release", {})[1] == {"released": True}
    assert provider.unloaded == ["qwen2.5vl:7b"]


def test_screen_helper_that_cannot_start_does_not_touch_the_chat(make_server):
    chat = ScreenChat(FakeVisionProvider())
    srv = ChatServer(0, chat)
    srv.screen = lambda: (_ for _ in ()).throw(ImportError("broken install"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        status, data = call(srv, "GET", "/api/screen/status")
        assert data["enabled"] is False and "broken install" in data["error"]
        status, data = call(srv, "POST", "/api/screen/ask", {"question": "q", "image": IMAGE})
        assert status == 503
        assert call(srv, "POST", "/api/send", {"text": "hi"})[1]["output"] == "echo hi"
    finally:
        srv.shutdown()
        srv.server_close()
