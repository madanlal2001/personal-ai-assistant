"""
The bubble's GTK 3 windows. Kept thin: every decision is in controller.py.

Runs under XWayland (GDK_BACKEND=x11, set in __main__.py): on GNOME
Wayland a native window can't ask to stay on top, an X11 window can.

- The bubble: a small round "J" button, always on top. Click: open or
  close the panel. Drag: move it (the place is remembered). Right-click:
  menu. It turns orange while a screenshot is held in memory.
- The panel: "Look at my screen", "Discard", the conversation, and a box
  to type in.
- One bubble only (Gtk.Application): `jarvis bubble --activate` (the
  shortcut) reaches the running bubble, which takes a screenshot and opens
  the panel.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, Gio, GLib, Gtk  # noqa: E402

from app.bubble.client import JarvisClient  # noqa: E402
from app.bubble.controller import BubbleController  # noqa: E402

APP_ID = "local.jarvis.Bubble"
BUBBLE_SIZE = 56
PANEL_WIDTH, PANEL_HEIGHT = 380, 470
MARGIN = 24
HIDE_BEFORE_CAPTURE_MS = 350  # let the compositor remove the bubble from the picture
TICK_SECONDS = 15
POSITION_FILE = Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config")) / "jarvis" / "bubble.json"

CSS = b"""
#bubble-window, #panel-window { background-color: transparent; }
#bubble { background-color: #1f6feb; color: white; border-radius: 28px;
          font-weight: bold; font-size: 20px; }
#bubble.holding { background-color: #d97706; }
#panel { background-color: #1e1f24; color: #e8e8e8; border-radius: 12px; padding: 10px;
         border: 1px solid #3a3b44; }
#panel textview, #panel textview text { background-color: #16171b; color: #e8e8e8; }
#status { color: #a0a4ad; font-size: 11px; }
"""


class GtkView:
    """The controller's view; safe to call from any thread."""

    def __init__(self, ui: "BubbleUI") -> None:
        self._ui = ui

    def show_message(self, kind, text):
        GLib.idle_add(self._ui.append, kind, text)

    def set_status(self, text):
        GLib.idle_add(self._ui.status.set_text, text)

    def set_holding(self, holding):
        GLib.idle_add(self._ui.show_holding, holding)


def _transparent(window: Gtk.Window) -> None:
    visual = window.get_screen().get_rgba_visual()
    if visual is not None:
        window.set_visual(visual)
        window.set_app_paintable(True)


def _workarea() -> Gdk.Rectangle:
    display = Gdk.Display.get_default()
    monitor = display.get_primary_monitor() or display.get_monitor(0)
    return monitor.get_workarea()


class BubbleUI:
    def __init__(self, app: Gtk.Application) -> None:
        self.app = app
        self.controller = BubbleController(JarvisClient(), GtkView(self))
        self._press = None
        self._dragged = False
        self._busy = False
        self._build_bubble()
        self._build_panel()
        GLib.timeout_add_seconds(TICK_SECONDS, self._tick)

    # -- building ---------------------------------------------------------

    def _build_bubble(self) -> None:
        w = self.bubble = Gtk.Window(application=self.app, title="Jarvis")
        w.set_name("bubble-window")
        w.set_decorated(False)
        w.set_resizable(False)
        w.set_keep_above(True)
        w.set_skip_taskbar_hint(True)
        w.set_skip_pager_hint(True)
        w.set_accept_focus(False)
        w.set_type_hint(Gdk.WindowTypeHint.UTILITY)
        w.stick()  # on every workspace
        _transparent(w)
        box = self.bubble_box = Gtk.EventBox()
        box.set_name("bubble")
        box.set_size_request(BUBBLE_SIZE, BUBBLE_SIZE)
        box.add(Gtk.Label(label="J"))
        box.set_tooltip_text("Jarvis: click to chat, drag to move, right-click for more")
        box.add_events(Gdk.EventMask.BUTTON_PRESS_MASK | Gdk.EventMask.BUTTON_RELEASE_MASK
                       | Gdk.EventMask.POINTER_MOTION_MASK)
        box.connect("button-press-event", self._on_press)
        box.connect("motion-notify-event", self._on_motion)
        box.connect("button-release-event", self._on_release)
        w.add(box)
        w.connect("configure-event", self._on_moved)
        x, y = self._saved_position()
        w.move(x, y)
        w.show_all()

        menu = self.menu = Gtk.Menu()
        for label, action in (("Open Jarvis", self.toggle_panel), ("Look at my screen", self.look),
                              ("Quit the bubble", self.quit)):
            item = Gtk.MenuItem(label=label)
            item.connect("activate", lambda _i, a=action: a())
            menu.append(item)
        menu.show_all()

    def _build_panel(self) -> None:
        w = self.panel = Gtk.Window(application=self.app, title="Jarvis")
        w.set_name("panel-window")
        w.set_decorated(False)
        w.set_keep_above(True)
        w.set_skip_taskbar_hint(True)
        w.set_skip_pager_hint(True)
        w.set_default_size(PANEL_WIDTH, PANEL_HEIGHT)
        w.connect("delete-event", lambda *_: (self.close_panel(), True)[1])
        w.connect("key-press-event", self._on_panel_key)
        _transparent(w)

        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        outer.set_name("panel")

        header = Gtk.Box(spacing=6)
        title = Gtk.Label()
        title.set_markup("<b>Jarvis</b>")
        header.pack_start(title, False, False, 0)
        close = Gtk.Button(label="✕")
        close.set_relief(Gtk.ReliefStyle.NONE)
        close.set_tooltip_text("Close (forgets the screenshot)")
        close.connect("clicked", lambda _b: self.close_panel())
        header.pack_end(close, False, False, 0)
        outer.pack_start(header, False, False, 0)

        buttons = Gtk.Box(spacing=6)
        self.look_button = Gtk.Button(label="📷 Look at my screen")
        self.look_button.connect("clicked", lambda _b: self.look())
        self.discard_button = Gtk.Button(label="Discard")
        self.discard_button.set_sensitive(False)
        self.discard_button.connect("clicked", lambda _b: self.controller.discard())
        buttons.pack_start(self.look_button, True, True, 0)
        buttons.pack_start(self.discard_button, False, False, 0)
        outer.pack_start(buttons, False, False, 0)

        self.status = Gtk.Label(label="Ask Jarvis anything, or press Look to ask about your screen.")
        self.status.set_name("status")
        self.status.set_line_wrap(True)
        self.status.set_xalign(0)
        outer.pack_start(self.status, False, False, 0)

        self.text = Gtk.TextView(editable=False, cursor_visible=False, wrap_mode=Gtk.WrapMode.WORD_CHAR)
        self.text.set_left_margin(6)
        self.text.set_right_margin(6)
        buf = self.text.get_buffer()
        buf.create_tag("you", weight=700, foreground="#9cc3ff")
        buf.create_tag("jarvis", foreground="#e8e8e8")
        buf.create_tag("info", style=2, foreground="#a0a4ad")  # italic
        buf.create_tag("error", foreground="#ff8a80")
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.add(self.text)
        outer.pack_start(scroll, True, True, 0)

        row = Gtk.Box(spacing=6)
        self.entry = Gtk.Entry()
        self.entry.set_placeholder_text("Ask about the screen, or anything…")
        self.entry.connect("activate", lambda _e: self.send())
        self.ask_button = Gtk.Button(label="Ask")
        self.ask_button.connect("clicked", lambda _b: self.send())
        row.pack_start(self.entry, True, True, 0)
        row.pack_start(self.ask_button, False, False, 0)
        outer.pack_start(row, False, False, 0)

        w.add(outer)
        outer.show_all()

    # -- panel ------------------------------------------------------------

    def open_panel(self) -> None:
        bx, by = self.bubble.get_position()
        area = _workarea()
        x = min(max(area.x, bx + BUBBLE_SIZE - PANEL_WIDTH), area.x + area.width - PANEL_WIDTH)
        y = by - PANEL_HEIGHT - 8
        if y < area.y:
            y = min(by + BUBBLE_SIZE + 8, area.y + area.height - PANEL_HEIGHT)
        self.panel.move(x, y)
        self.panel.show()
        self.panel.present_with_time(Gtk.get_current_event_time() or Gdk.CURRENT_TIME)
        self.entry.grab_focus()

    def close_panel(self) -> None:
        self.panel.hide()
        threading.Thread(target=self.controller.close, daemon=True).start()

    def toggle_panel(self) -> None:
        if self.panel.get_visible():
            self.close_panel()
        else:
            self.open_panel()

    def look(self) -> None:
        """Screenshot on the user's request: hide our windows, capture, come back."""
        if not self.controller.screen_enabled():
            self.open_panel()
            self.append("info", self.controller.screen_off_reason())
            return
        self.panel.hide()
        self.bubble.hide()
        GLib.timeout_add(HIDE_BEFORE_CAPTURE_MS, self._capture_then_show)

    def _capture_then_show(self) -> bool:
        try:
            self.controller.take_screenshot()
        finally:
            self.bubble.show_all()
            self.open_panel()
        return False

    def send(self) -> None:
        question = self.entry.get_text().strip()
        if not question or self._busy:
            return
        self.entry.set_text("")
        self._set_busy(True)

        def work():
            try:
                self.controller.ask(question)
            finally:
                GLib.idle_add(self._set_busy, False)

        threading.Thread(target=work, daemon=True).start()

    def append(self, kind: str, text: str) -> bool:
        buf = self.text.get_buffer()
        prefix = {"you": "You: ", "jarvis": "Jarvis: "}.get(kind, "")
        if buf.get_char_count():
            buf.insert(buf.get_end_iter(), "\n\n")
        buf.insert_with_tags_by_name(buf.get_end_iter(), prefix + text, kind)
        self.text.scroll_to_mark(buf.get_insert(), 0, False, 0, 0)
        GLib.idle_add(lambda: self.text.scroll_to_iter(buf.get_end_iter(), 0, False, 0, 0) and False)
        return False

    def show_holding(self, holding: bool) -> bool:
        style = self.bubble_box.get_style_context()
        (style.add_class if holding else style.remove_class)("holding")
        self.discard_button.set_sensitive(holding)
        return False

    def _set_busy(self, busy: bool) -> bool:
        self._busy = busy
        for widget in (self.entry, self.ask_button, self.look_button):
            widget.set_sensitive(not busy)
        if not busy:
            self.entry.grab_focus()
        return False

    def _on_panel_key(self, _w, event) -> bool:
        if event.keyval == Gdk.KEY_Escape:
            self.close_panel()
            return True
        return False

    # -- bubble: click, drag, menu ----------------------------------------

    def _on_press(self, _w, event) -> bool:
        if event.button == 3:
            self.menu.popup_at_pointer(event)
            return True
        if event.button == 1:
            self._press = (event.x_root, event.y_root)
            self._dragged = False
        return True

    def _on_motion(self, _w, event) -> bool:
        if self._press and not self._dragged:
            dx, dy = event.x_root - self._press[0], event.y_root - self._press[1]
            if dx * dx + dy * dy > 36:
                self._dragged = True
                self._press = None
                self.bubble.begin_move_drag(1, int(event.x_root), int(event.y_root), event.time)
        return True

    def _on_release(self, _w, event) -> bool:
        if event.button == 1 and self._press and not self._dragged:
            self.toggle_panel()
        self._press = None
        return True

    def _on_moved(self, window, _event) -> bool:
        x, y = window.get_position()
        try:
            POSITION_FILE.parent.mkdir(parents=True, exist_ok=True)
            POSITION_FILE.write_text(json.dumps({"x": x, "y": y}))
        except OSError:
            pass
        return False

    def _saved_position(self) -> tuple[int, int]:
        area = _workarea()
        default = (area.x + area.width - BUBBLE_SIZE - MARGIN, area.y + area.height - BUBBLE_SIZE - MARGIN)
        try:
            saved = json.loads(POSITION_FILE.read_text())
            x, y = int(saved["x"]), int(saved["y"])
        except (OSError, ValueError, KeyError, TypeError):
            return default
        inside = (area.x <= x <= area.x + area.width - BUBBLE_SIZE
                  and area.y <= y <= area.y + area.height - BUBBLE_SIZE)
        return (x, y) if inside else default

    # -- life cycle -------------------------------------------------------

    def _tick(self) -> bool:
        threading.Thread(target=self.controller.tick, daemon=True).start()
        return True

    def quit(self) -> None:
        self.panel.hide()
        self.bubble.hide()
        try:
            self.controller.close()
        finally:
            self.app.quit()


class BubbleApp(Gtk.Application):
    def __init__(self) -> None:
        super().__init__(application_id=APP_ID, flags=Gio.ApplicationFlags.HANDLES_COMMAND_LINE)
        self.ui: BubbleUI | None = None

    def do_startup(self):
        Gtk.Application.do_startup(self)
        provider = Gtk.CssProvider()
        provider.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_screen(Gdk.Screen.get_default(), provider,
                                                 Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        self.ui = BubbleUI(self)

    def do_command_line(self, command_line):
        args = command_line.get_arguments()[1:]
        if "--activate" in args:
            self.ui.look()  # the shortcut: the user asked for a screenshot now
        elif "--quit" in args:
            self.ui.quit()
        else:
            self.ui.bubble.present()
        return 0


def run(argv: list[str]) -> int:
    app = BubbleApp()
    if "--quit" in argv:
        app.register(None)
        if not app.get_is_remote():  # no bubble is running: nothing to close
            return 0
    return app.run(argv)
