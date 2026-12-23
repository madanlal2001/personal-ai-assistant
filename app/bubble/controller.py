"""
What the bubble does, without any GTK, so it can be tested.

The view (ui.py, or a fake in tests) shows things; the controller decides.
Every failure becomes a message in the panel: nothing here raises to the
GTK loop.

- take_screenshot(): only called when the user pressed the shortcut or
  the "Look at my screen" button. Goes through ScreenAccess with
  reason "user". The image is scaled, checked and kept in memory only.
- ask(): with a screenshot held, the question goes to the screen helper
  (with the earlier questions about the same screenshot); without one it
  goes to normal Jarvis chat, so the bubble is also a quick chat box.
- discard()/close(): forget the screenshot and free the GPU for the text model.
- tick(): every 15 s: drop an expired screenshot, keep the server awake,
  show due reminders. It never captures anything.
"""

from __future__ import annotations

from typing import Callable, Protocol

from app.bubble.client import ClientError
from app.screen.capture import (CaptureCancelled, CaptureError, HeldShot, PortalCapture, Scaler,
                                ScreenAccess, scale_image)
from app.screen.image import ScreenImageError, check_image

SCREEN_OFF = "The screen helper is off. Set VISION_MODEL in .env (see the README section 'Screen helper'). You can still chat here."
FIRST_ANSWER_HINT = "Looking… the first screen question can take about 10 s."


class View(Protocol):
    def show_message(self, kind: str, text: str) -> None: ...  # kind: you, jarvis, info, error
    def set_status(self, text: str) -> None: ...
    def set_holding(self, holding: bool) -> None: ...


def default_access(interactive: bool) -> ScreenAccess:
    return ScreenAccess(PortalCapture(interactive=interactive))


class BubbleController:
    def __init__(self, client, view: View,
                 make_access: Callable[[bool], ScreenAccess] = default_access,
                 scaler: Scaler | None = None, held: HeldShot | None = None) -> None:
        self._client = client
        self._view = view
        self._make_access = make_access
        self._scaler = scaler
        self._held = held or HeldShot()
        self._turns: list[dict] = []
        self._holding = False
        self._status: dict | None = None
        self._asked_screen = False

    # -- status -----------------------------------------------------------

    def screen_status(self, refresh: bool = False) -> dict:
        if self._status is None or refresh:
            try:
                self._status = self._client.screen_status()
            except ClientError as exc:
                return {"enabled": False, "error": str(exc)}
        return self._status

    def screen_enabled(self) -> bool:
        return bool(self.screen_status().get("enabled"))

    def screen_off_reason(self) -> str:
        status = self.screen_status()
        return status.get("error") or SCREEN_OFF

    # -- screenshot -------------------------------------------------------

    def take_screenshot(self) -> bool:
        status = self.screen_status(refresh=True)
        if not status.get("enabled"):
            self._view.show_message("info", status.get("error") or SCREEN_OFF)
            return False
        max_side = int(status.get("max_side", 1280))
        max_bytes = int(status.get("max_image_bytes", 4 * 1024 * 1024))
        raw = image = None
        try:
            raw = self._make_access(status.get("capture") == "pick").request("user")
            image = scale_image(raw, max_side, self._scaler)
            check_image(image, max_bytes, max_side)
        except CaptureCancelled as exc:
            self._view.show_message("info", str(exc))
            return False
        except (CaptureError, ScreenImageError) as exc:
            self._view.show_message("error", str(exc))
            return False
        except Exception as exc:  # never let a capture problem crash the bubble
            self._view.show_message("error", f"Couldn't take the screenshot: {exc}")
            return False
        finally:
            del raw
        self._held.put(image)
        self._turns = []
        self._set_holding(True)
        self._view.set_status("📷 Screenshot taken (kept in memory for 3 min). Ask about it, or Discard.")
        return True

    def discard(self) -> None:
        had = self._held.discard() or self._holding
        self._turns = []
        self._set_holding(False)
        if had:
            self._view.set_status("Screenshot discarded.")
        self._release()

    def close(self) -> None:
        """The panel was closed or the bubble is quitting."""
        self.discard()

    # -- asking -----------------------------------------------------------

    def ask(self, question: str) -> None:
        question = (question or "").strip()
        if not question:
            return
        self._view.show_message("you", question)
        image = self._held.get()
        if image is None and self._holding:
            self._set_holding(False)
            self._turns = []
            self._view.show_message("info", "The screenshot expired, so this goes to Jarvis without it.")
            self._release()
        try:
            if image is not None:
                self._ask_screen(question, image)
            else:
                output = self._client.send(question)
                self._view.show_message("jarvis", output or "(no reply)")
        except ClientError as exc:
            self._view.show_message("error", str(exc))
        except Exception as exc:
            self._view.show_message("error", f"Something went wrong: {exc}")

    def _ask_screen(self, question: str, image: str) -> None:
        if not self._asked_screen:
            self._view.set_status(FIRST_ANSWER_HINT)
        reply = self._client.ask_screen(question, image, list(self._turns))
        self._asked_screen = True
        if reply.get("error"):
            self._view.show_message("error", reply["error"])
            return
        answer = str(reply.get("answer", "")).strip()
        self._turns.append({"question": question, "answer": answer})
        self._view.show_message("jarvis", answer)
        if reply.get("note"):
            self._view.show_message("info", reply["note"])
        self._view.set_status("📷 Screenshot held. Ask a follow-up, or Discard.")

    # -- every 15 s -------------------------------------------------------

    def tick(self) -> None:
        if self._holding and self._held.get() is None:
            self._set_holding(False)
            self._turns = []
            self._view.set_status("The screenshot expired and was forgotten.")
            self._release()
        try:
            reminders = str(self._client.ping().get("reminders") or "").strip()
        except ClientError:
            return  # shown when the user asks something
        if reminders:
            self._view.show_message("info", reminders)

    # -- helpers ----------------------------------------------------------

    def _set_holding(self, holding: bool) -> None:
        if holding != self._holding:
            self._holding = holding
            self._view.set_holding(holding)

    def _release(self) -> None:
        if not self._asked_screen:
            return
        self._asked_screen = False
        try:
            self._client.release()
        except ClientError:
            pass  # the vision model unloads by itself after VISION_KEEP_ALIVE
