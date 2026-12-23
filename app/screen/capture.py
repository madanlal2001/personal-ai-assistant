"""
Taking a screenshot, for the bubble (runs under the system python, which
has GTK; uses only the standard library at import time).

- ScreenAccess is the one gate every capture goes through. It only allows
  reason="user": a capture the user asked for this moment (the shortcut or
  the "Look at my screen" button). There is no timer or background
  capture; a future watch mode would have to add its own reason and policy
  here, on purpose.
- PortalCapture asks the desktop for the screenshot through the
  xdg-desktop-portal (the only way on GNOME/Wayland). GNOME may show its
  own permission dialog. The portal saves the image to a file and returns
  its address: the file is checked (a fresh, regular image file), read
  into memory and deleted at once. Nothing else is ever deleted.
- scale_image shrinks the screenshot (fewer tokens for the model, less to
  send) and HeldShot keeps it in memory for follow-up questions, for a few
  minutes at most.
"""

from __future__ import annotations

import base64
import os
import stat
import time
import uuid
from dataclasses import dataclass
from typing import Callable
from urllib.parse import unquote, urlparse

ALLOWED_REASONS = frozenset({"user"})
PORTAL_FILE_MAX_AGE_SECONDS = 60
PORTAL_FILE_MAX_BYTES = 64 * 1024 * 1024
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
HOLD_SECONDS = 180
JPEG_QUALITY = "90"


class CaptureError(Exception):
    """The screenshot couldn't be taken; the message is shown to the user."""


class CaptureCancelled(CaptureError):
    pass


class CaptureNotAllowed(PermissionError):
    """A capture that the user didn't ask for. Never shown as a dialog: it's a bug."""


# -- the gate -------------------------------------------------------------------

class ScreenAccess:
    def __init__(self, capturer: "PortalCapture") -> None:
        self._capturer = capturer
        self.count = 0

    def request(self, reason: str) -> bytes:
        if reason not in ALLOWED_REASONS:
            raise CaptureNotAllowed(f"screen capture for {reason!r} is not allowed")
        self.count += 1
        return self._capturer.capture()


# -- the portal -----------------------------------------------------------------

PortalCall = Callable[[bool], "tuple[int, str | None]"]


class PortalCapture:
    """call_portal(interactive) -> (response code, file URI). Code 0 is
    success, 1 means the user cancelled, anything else is a failure."""

    def __init__(self, call_portal: PortalCall | None = None, interactive: bool = False,
                 now: Callable[[], float] = time.time) -> None:
        self._call = call_portal or portal_screenshot
        self._interactive = interactive
        self._now = now

    def capture(self) -> bytes:
        try:
            code, uri = self._call(self._interactive)
        except CaptureError:
            raise
        except Exception as exc:
            raise CaptureError(f"The desktop couldn't take a screenshot: {exc}") from exc
        if code == 1:
            raise CaptureCancelled("Screenshot cancelled.")
        if code != 0 or not uri:
            raise CaptureError("The desktop refused the screenshot. Allow screenshots for Jarvis when "
                               "GNOME asks, or check Settings > Apps.")
        path = self._checked_path(uri)
        try:
            with open(path, "rb") as f:
                return f.read(PORTAL_FILE_MAX_BYTES + 1)
        except OSError as exc:
            raise CaptureError(f"Couldn't read the screenshot: {exc}") from exc
        finally:
            try:
                os.unlink(path)  # the image lives in memory only
            except OSError:
                pass

    def _checked_path(self, uri: str) -> str:
        """Only a fresh, regular image file the portal just wrote may be read
        and deleted. Anything else is refused and left alone."""
        parsed = urlparse(uri)
        if parsed.scheme != "file" or parsed.netloc not in ("", "localhost"):
            raise CaptureError("The desktop returned the screenshot in an unexpected place.")
        path = unquote(parsed.path)
        if not os.path.isabs(path) or not path.lower().endswith(IMAGE_SUFFIXES):
            raise CaptureError("The desktop returned something that isn't a screenshot.")
        try:
            info = os.lstat(path)
        except OSError as exc:
            raise CaptureError("The screenshot file is missing.") from exc
        if not stat.S_ISREG(info.st_mode):  # also refuses symlinks
            raise CaptureError("The desktop returned something that isn't a screenshot.")
        if abs(self._now() - info.st_mtime) > PORTAL_FILE_MAX_AGE_SECONDS:
            raise CaptureError("The desktop returned an old file, not a new screenshot.")
        if info.st_size > PORTAL_FILE_MAX_BYTES:
            raise CaptureError("The screenshot file is too big.")
        return path


def portal_screenshot(interactive: bool, timeout_seconds: int = 120) -> tuple[int, str | None]:
    """Ask xdg-desktop-portal for a screenshot and wait for its answer.
    Runs a nested GLib loop, so call it from the GTK main thread."""
    from gi.repository import Gio, GLib  # system python only

    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    token = "jarvis_" + uuid.uuid4().hex[:12]
    sender = bus.get_unique_name().lstrip(":").replace(".", "_")
    handle = f"/org/freedesktop/portal/desktop/request/{sender}/{token}"
    result: dict = {}
    loop = GLib.MainLoop()

    def on_response(_conn, _sender, _path, _iface, _signal, params, *_user):
        code, results = params.unpack()
        result["code"], result["uri"] = code, results.get("uri")
        loop.quit()

    def on_timeout():
        result.setdefault("code", 2)
        loop.quit()
        return False

    # Subscribe before calling, so a quick answer isn't missed.
    sub = bus.signal_subscribe("org.freedesktop.portal.Desktop", "org.freedesktop.portal.Request",
                               "Response", handle, None, Gio.DBusSignalFlags.NONE, on_response)
    timer = None
    try:
        options = {"handle_token": GLib.Variant("s", token), "interactive": GLib.Variant("b", interactive)}
        bus.call_sync("org.freedesktop.portal.Desktop", "/org/freedesktop/portal/desktop",
                      "org.freedesktop.portal.Screenshot", "Screenshot",
                      GLib.Variant("(sa{sv})", ("", options)), GLib.VariantType("(o)"),
                      Gio.DBusCallFlags.NONE, -1, None)
        timer = GLib.timeout_add_seconds(timeout_seconds, on_timeout)
        loop.run()
    finally:
        bus.signal_unsubscribe(sub)
        if timer is not None and "uri" in result:
            GLib.source_remove(timer)
    return result.get("code", 2), result.get("uri")


# -- scaling and holding --------------------------------------------------------

Scaler = Callable[[bytes, int], bytes]


def scale_image(data: bytes, max_side: int, scaler: Scaler | None = None) -> bytes:
    """Shrink so neither side is over max_side; returns JPEG (or the input
    if it is already small enough and the scaler leaves it)."""
    try:
        return (scaler or gdk_scale)(data, max_side)
    except CaptureError:
        raise
    except Exception as exc:
        raise CaptureError(f"Couldn't prepare the screenshot: {exc}") from exc


def gdk_scale(data: bytes, max_side: int) -> bytes:
    import gi
    gi.require_version("GdkPixbuf", "2.0")
    from gi.repository import GdkPixbuf

    loader = GdkPixbuf.PixbufLoader()
    loader.write(data)
    loader.close()
    pixbuf = loader.get_pixbuf()
    w, h = pixbuf.get_width(), pixbuf.get_height()
    factor = min(1.0, max_side / max(w, h))
    if factor < 1.0:
        pixbuf = pixbuf.scale_simple(max(1, int(w * factor)), max(1, int(h * factor)),
                                     GdkPixbuf.InterpType.BILINEAR)
    if pixbuf.get_has_alpha():
        pixbuf = pixbuf.composite_color_simple(pixbuf.get_width(), pixbuf.get_height(),
                                               GdkPixbuf.InterpType.NEAREST, 255, 8, 0xFFFFFF, 0xFFFFFF)
    ok, out = pixbuf.save_to_bufferv("jpeg", ["quality"], [JPEG_QUALITY])
    if not ok:
        raise CaptureError("Couldn't prepare the screenshot.")
    return bytes(out)


@dataclass
class _Shot:
    b64: str
    taken_at: float


class HeldShot:
    """The current screenshot, in memory only, for a few minutes at most."""

    def __init__(self, hold_seconds: float = HOLD_SECONDS, clock: Callable[[], float] = time.monotonic) -> None:
        self._hold = hold_seconds
        self._clock = clock
        self._shot: _Shot | None = None

    def put(self, image: bytes) -> None:
        self._shot = _Shot(base64.b64encode(image).decode(), self._clock())

    def get(self) -> str | None:
        """The image (base64), or None if there is none or it expired."""
        if self._shot and self._clock() - self._shot.taken_at > self._hold:
            self._shot = None
        return self._shot.b64 if self._shot else None

    def seconds_left(self) -> int:
        if not self.get():
            return 0
        return max(0, int(self._hold - (self._clock() - self._shot.taken_at)))

    def discard(self) -> bool:
        had = self._shot is not None
        self._shot = None
        return had
