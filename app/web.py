"""
Chat window: a small local web server for the same assistant.

    python -m app.web          (or: jarvis app)

It answers through ChatSession, exactly like the terminal chat, and
shows the result in a page (app/web_static/index.html). It listens on
127.0.0.1 only, so nothing on the network can reach it, and it only
accepts requests addressed to that local address: a web page from
elsewhere can't use it to read your notes or run commands.

The server stops by itself a few minutes after the last window is
closed (the page checks in every 15 seconds while it is open, and gets
any reminders that have come due in the reply).

The screen bubble (app/bubble) is another client of this server: it uses
the same routes plus /api/screen/*. The screen helper is optional: it is
set up on first use, and if it fails only that request gets an error.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

DEFAULT_PORT = 8765
IDLE_SHUTDOWN_SECONDS = 180
HISTORY_LIMIT = 40
MAX_INPUT_CHARS = 20_000
SCREEN_EXTRA_BYTES = 64 * 1024  # question and follow-ups next to the image
PAGE = Path(__file__).parent / "web_static" / "index.html"


def clean_output(text: str) -> str:
    """Drop the terminal's "assistant> " prefix; the window shows who is speaking."""
    lines = [line[len("assistant> "):] if line.startswith("assistant> ") else line
             for line in text.splitlines()]
    return "\n".join(lines).strip()


class ChatServer(HTTPServer):
    """Single-threaded on purpose: the chat's SQLite connections only work
    on the thread that opened them, and the assistant answers one question
    at a time anyway."""

    def __init__(self, port: int, chat) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.chat = chat
        self.port = self.server_address[1]
        self.last_seen = time.monotonic()
        self.busy = 0
        self.startup_text = clean_output(self.capture(chat.startup_messages, True))
        self._screen = None

    def screen(self):
        """The ScreenAssistant, made on first use so the chat never depends on it."""
        if self._screen is None:
            from app.screen.ask import ScreenAssistant
            chat = self.chat
            self._screen = ScreenAssistant(chat.provider, chat.settings, chat.memory_store,
                                           session_id=lambda: chat.session_id)
        return self._screen

    def capture(self, fn, *args) -> str:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            fn(*args)
        return out.getvalue()

    def allowed_hosts(self) -> set[str]:
        return {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    def idle_too_long(self) -> bool:
        return not self.busy and time.monotonic() - self.last_seen > IDLE_SHUTDOWN_SECONDS


class Handler(BaseHTTPRequestHandler):
    server: ChatServer

    def log_message(self, format, *args):  # keep the log quiet
        pass

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data) -> None:
        self._send(status, json.dumps(data).encode(), "application/json")

    def _trusted(self) -> bool:
        """Reject requests not addressed to this server's own local
        address (DNS rebinding) and requests sent by other sites."""
        if self.headers.get("Host") not in self.server.allowed_hosts():
            return False
        origin = self.headers.get("Origin")
        return origin is None or origin.removeprefix("http://") in self.server.allowed_hosts()

    def do_GET(self):
        if not self._trusted():
            return self._send(403, b"Forbidden", "text/plain")
        self.server.last_seen = time.monotonic()
        if self.path == "/":
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/ping":
            reminders = clean_output(self.server.capture(self.server.chat.show_due_reminders))
            return self._json(200, {"ok": True, "reminders": reminders})
        if self.path == "/api/history":
            chat = self.server.chat
            messages = chat.memory_store.get_recent_messages(chat.session_id, HISTORY_LIMIT)
            return self._json(200, {
                "messages": [{"role": m.role, "content": m.content} for m in messages],
                "startup": self.server.startup_text,
                "model": chat.settings.ollama_model,
            })
        if self.path == "/api/screen/status":
            try:
                return self._json(200, self.server.screen().status())
            except Exception as exc:
                return self._json(200, {"enabled": False, "error": f"Screen helper unavailable: {exc}"})
        self._send(404, b"Not found", "text/plain")

    def do_POST(self):
        # A JSON body can't be sent cross-site without the browser asking
        # permission first, which this server never grants.
        if not self._trusted() or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self._send(403, b"Forbidden", "text/plain")
        if self.path in ("/api/screen/ask", "/api/screen/release"):
            return self._screen_post()
        if self.path != "/api/send":
            return self._send(404, b"Not found", "text/plain")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_INPUT_CHARS * 4:
                return self._json(413, {"error": "Message too long."})
            text = str(json.loads(self.rfile.read(length) or b"{}").get("text", "")).strip()
        except (ValueError, AttributeError):
            return self._json(400, {"error": "Bad request."})
        if not text:
            return self._json(400, {"error": "Empty message."})
        if len(text) > MAX_INPUT_CHARS:
            return self._json(413, {"error": "Message too long."})
        if text == "/exit":
            return self._json(200, {"output": "Close this window to quit."})

        self.server.busy += 1
        try:
            output = self.server.capture(self.server.chat.handle, text)
        except Exception as exc:  # show the problem instead of a silent failure
            output = f"Something went wrong: {exc}"
        finally:
            self.server.busy -= 1
            self.server.last_seen = time.monotonic()
        self._json(200, {"output": clean_output(output) or "(no reply)"})

    def _screen_post(self):
        """/api/screen/ask {question, image (base64), history} and
        /api/screen/release. The image is only held for this request."""
        from app.screen.ask import ScreenUnavailable

        self.server.last_seen = time.monotonic()
        try:
            screen = self.server.screen()
            limit = screen.status()["max_image_bytes"] * 4 // 3 + SCREEN_EXTRA_BYTES
            length = int(self.headers.get("Content-Length", "0"))
            if length > limit:
                return self._json(413, {"error": "The screenshot is too big."})
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("not an object")
        except (ValueError, KeyError):
            return self._json(400, {"error": "Bad request."})
        except Exception as exc:
            return self._json(503, {"error": f"Screen helper unavailable: {exc}"})

        if self.path == "/api/screen/release":
            try:
                return self._json(200, {"released": screen.release()})
            except Exception as exc:
                return self._json(200, {"released": False, "error": str(exc)})

        self.server.busy += 1
        try:
            answer = screen.ask(body.get("question", ""), body.get("image", ""), body.get("history"))
            return self._json(200, {"answer": answer.text, "note": answer.note})
        except ScreenUnavailable as exc:
            return self._json(200, {"error": str(exc)})
        except Exception as exc:  # never let the screen helper take the server down
            return self._json(200, {"error": f"Something went wrong: {exc}"})
        finally:
            del body
            self.server.busy -= 1
            self.server.last_seen = time.monotonic()


def _stop_when_idle(server: ChatServer) -> None:
    while True:
        time.sleep(15)
        if server.idle_too_long():
            server.shutdown()
            return


def main() -> None:
    from app.main import ALREADY_RUNNING, ChatSession, claim_single_instance, configure_logging

    configure_logging()
    port = int(os.getenv("WEB_PORT", str(DEFAULT_PORT)))
    if not claim_single_instance():
        print(ALREADY_RUNNING, file=sys.stderr)
        sys.exit(1)
    chat = ChatSession()
    if not chat.provider.is_available():
        print("Could not reach the Ollama server. Start it with `ollama serve`.", file=sys.stderr)
        sys.exit(1)
    server = ChatServer(port, chat)
    threading.Thread(target=_stop_when_idle, args=(server,), daemon=True).start()
    print(f"Chat window ready at http://127.0.0.1:{server.port}", flush=True)
    server.serve_forever()
    chat.finish()  # the window was closed: write the diary


if __name__ == "__main__":
    main()
