"""Screen capture (step 3): the user-only gate, portal answers, the portal
file handling, scaling and holding the image. A fake portal is used: the
real one is made to fail, so no test can take a real screenshot."""

import base64
import os
import subprocess
import sys
import time

import pytest

from app.screen import capture as capture_module
from app.screen.capture import (CaptureCancelled, CaptureError, CaptureNotAllowed, HeldShot, PortalCapture,
                                ScreenAccess, scale_image)


@pytest.fixture(autouse=True)
def no_real_portal(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a test tried to use the real screenshot portal")
    monkeypatch.setattr(capture_module, "portal_screenshot", refuse)
    monkeypatch.setattr(capture_module, "gdk_scale", refuse)


def portal_file(tmp_path, name="Screenshot.png", data=b"\x89PNG fake", age=0):
    path = tmp_path / name
    path.write_bytes(data)
    if age:
        old = time.time() - age
        os.utime(path, (old, old))
    return path


def fake_portal(code, uri, calls=None):
    def call(interactive):
        if calls is not None:
            calls.append(interactive)
        return code, uri
    return call


# --- the gate ------------------------------------------------------------------

class CountingCapturer:
    def __init__(self):
        self.calls = 0

    def capture(self):
        self.calls += 1
        return b"img"


def test_only_user_requests_can_capture():
    capturer = CountingCapturer()
    access = ScreenAccess(capturer)
    assert access.request("user") == b"img"
    for reason in ("watch", "timer", "background", "model", "", "USER"):
        with pytest.raises(CaptureNotAllowed):
            access.request(reason)
    assert capturer.calls == 1 and access.count == 1


def test_no_other_reason_is_allowed_yet():
    assert capture_module.ALLOWED_REASONS == frozenset({"user"})  # watch mode is not built


# --- portal answers ------------------------------------------------------------

def test_success_reads_the_file_and_deletes_it(tmp_path):
    path = portal_file(tmp_path, data=b"\x89PNG pixels")
    calls = []
    data = PortalCapture(fake_portal(0, path.as_uri(), calls)).capture()
    assert data == b"\x89PNG pixels"
    assert not path.exists()  # nothing left on disk
    assert calls == [False]  # quick mode by default


def test_pick_mode_asks_the_portal_to_be_interactive(tmp_path):
    calls = []
    PortalCapture(fake_portal(0, portal_file(tmp_path).as_uri(), calls), interactive=True).capture()
    assert calls == [True]


def test_cancel_and_refusal_are_clear_messages():
    with pytest.raises(CaptureCancelled, match="cancelled"):
        PortalCapture(fake_portal(1, None)).capture()
    with pytest.raises(CaptureError, match="refused"):
        PortalCapture(fake_portal(2, None)).capture()
    with pytest.raises(CaptureError, match="refused"):
        PortalCapture(fake_portal(0, None)).capture()


def test_portal_crash_becomes_a_message():
    def broken(interactive):
        raise OSError("no D-Bus session")
    with pytest.raises(CaptureError, match="no D-Bus session"):
        PortalCapture(broken).capture()


@pytest.mark.parametrize("uri", [
    "http://example.com/x.png",
    "file://otherhost/tmp/x.png",
    "file:relative.png",
])
def test_odd_addresses_are_refused(uri):
    with pytest.raises(CaptureError):
        PortalCapture(fake_portal(0, uri)).capture()


def test_files_that_are_not_fresh_images_are_refused_and_left_alone(tmp_path):
    old = portal_file(tmp_path, "old.png", age=3600)
    with pytest.raises(CaptureError, match="old file"):
        PortalCapture(fake_portal(0, old.as_uri())).capture()
    assert old.exists()  # the user's own file is never deleted

    text = portal_file(tmp_path, "notes.txt")
    with pytest.raises(CaptureError, match="isn't a screenshot"):
        PortalCapture(fake_portal(0, text.as_uri())).capture()
    assert text.exists()

    target = portal_file(tmp_path, "real.png")
    link = tmp_path / "link.png"
    link.symlink_to(target)
    with pytest.raises(CaptureError, match="isn't a screenshot"):
        PortalCapture(fake_portal(0, link.as_uri())).capture()
    assert link.exists() and target.exists()

    folder = tmp_path / "dir.png"
    folder.mkdir()
    with pytest.raises(CaptureError, match="isn't a screenshot"):
        PortalCapture(fake_portal(0, folder.as_uri())).capture()

    with pytest.raises(CaptureError, match="missing"):
        PortalCapture(fake_portal(0, (tmp_path / "gone.png").as_uri())).capture()


def test_names_with_spaces_work(tmp_path):
    path = portal_file(tmp_path, "Screenshot From 2026-12-21 10-00-00.png")
    assert PortalCapture(fake_portal(0, path.as_uri())).capture()
    assert not path.exists()


# --- scaling and holding ----------------------------------------------------------

def test_scaling_uses_the_given_scaler_and_wraps_errors():
    seen = []
    assert scale_image(b"raw", 1280, lambda data, side: seen.append((data, side)) or b"jpeg") == b"jpeg"
    assert seen == [(b"raw", 1280)]

    def broken(data, side):
        raise RuntimeError("bad image")
    with pytest.raises(CaptureError, match="bad image"):
        scale_image(b"raw", 1280, broken)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_held_shot_expires_and_can_be_discarded():
    clock = Clock()
    held = HeldShot(hold_seconds=180, clock=clock)
    assert held.get() is None
    held.put(b"img")
    assert held.get() == base64.b64encode(b"img").decode()
    clock.t += 100
    assert held.seconds_left() == 80
    clock.t += 81
    assert held.get() is None and held.seconds_left() == 0
    held.put(b"img2")
    assert held.discard() is True and held.get() is None
    assert held.discard() is False


# --- independence -----------------------------------------------------------------

def test_capture_module_imports_without_gtk():
    """The module loads with the standard library only (gi is imported only
    inside the functions that talk to the desktop)."""
    code = ("import sys, builtins\n"
            "real = builtins.__import__\n"
            "def guard(name, *a, **k):\n"
            "    if name == 'gi' or name.startswith('gi.'):\n"
            "        raise ImportError('gi imported at load time')\n"
            "    return real(name, *a, **k)\n"
            "builtins.__import__ = guard\n"
            "import app.screen.capture, app.screen.image\n"
            "print('ok')\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=os.path.dirname(os.path.dirname(__file__)))
    assert out.stdout.strip() == "ok", out.stderr
