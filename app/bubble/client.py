"""Talks to the chat server (app/web.py) on 127.0.0.1. Standard library
only, because the bubble runs under the system python."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Callable

DEFAULT_URL = f"http://127.0.0.1:{os.getenv('WEB_PORT', '8765')}"
NOT_RUNNING = "Jarvis isn't running. Start it with: jarvis bubble"
ASK_TIMEOUT = 300  # the first screen question loads the vision model; a CPU can be slow


class ClientError(Exception):
    """Shown to the user as it is."""


class JarvisClient:
    def __init__(self, base_url: str = DEFAULT_URL, urlopen: Callable[..., Any] | None = None) -> None:
        self._base = base_url.rstrip("/")
        self._urlopen = urlopen or urllib.request.urlopen

    def _call(self, method: str, path: str, body: dict | None = None, timeout: float = 10) -> dict:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self._base + path, data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with self._urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as exc:
            try:
                message = json.loads(exc.read() or b"{}").get("error")
            except (ValueError, AttributeError):
                message = None
            raise ClientError(message or f"Jarvis answered with an error ({exc.code}).") from exc
        except (urllib.error.URLError, ConnectionError) as exc:
            raise ClientError(NOT_RUNNING) from exc
        except TimeoutError as exc:
            raise ClientError("Jarvis took too long to answer.") from exc
        except ValueError as exc:
            raise ClientError("Jarvis sent an answer the bubble can't read.") from exc

    def screen_status(self) -> dict:
        return self._call("GET", "/api/screen/status")

    def ping(self) -> dict:
        return self._call("GET", "/api/ping")

    def send(self, text: str) -> str:
        return str(self._call("POST", "/api/send", {"text": text}, timeout=ASK_TIMEOUT).get("output", ""))

    def ask_screen(self, question: str, image_b64: str, history: list[dict]) -> dict:
        return self._call("POST", "/api/screen/ask",
                          {"question": question, "image": image_b64, "history": history}, timeout=ASK_TIMEOUT)

    def release(self) -> None:
        self._call("POST", "/api/screen/release", {})
