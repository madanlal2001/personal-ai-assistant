"""
The GNOME keyboard shortcut for the bubble (a "custom shortcut", the same
as Settings > Keyboard > Custom Shortcuts).

    python3 -m app.bubble.shortcut '<Super>j'   set it (or change it)
    python3 -m app.bubble.shortcut off          remove it
    python3 -m app.bubble.shortcut              show it
(normally through: jarvis bubble shortcut ...)

Only Jarvis's own entry is added or removed; other custom shortcuts are
kept. A key that GNOME or another shortcut already uses is refused.
Standard library only (runs under the system python); gsettings is
called through `run`, so tests use a fake.
"""

from __future__ import annotations

import ast
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

SCHEMA = "org.gnome.settings-daemon.plugins.media-keys"
LIST_KEY = "custom-keybindings"
ENTRY = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/jarvis-bubble/"
ENTRY_SCHEMA = f"{SCHEMA}.custom-keybinding:{ENTRY}"
DEFAULT_BINDING = "<Super>j"
NAME = "Jarvis: ask about the screen"
# Where GNOME keeps its own shortcuts, to avoid taking one that is in use.
TAKEN_SCHEMAS = ("org.gnome.desktop.wm.keybindings", "org.gnome.shell.keybindings",
                 "org.gnome.mutter.keybindings", "org.gnome.mutter.wayland.keybindings", SCHEMA)
_BINDING = re.compile(r"(?:<(?:Super|Primary|Control|Ctrl|Alt|Shift|Meta|Hyper)>)+(?:[A-Za-z0-9]|F[0-9]{1,2}|space)",
                      re.IGNORECASE)

Run = Callable[[list[str]], str]


class ShortcutError(Exception):
    pass


def gsettings(args: list[str]) -> str:
    result = subprocess.run(["gsettings", *args], capture_output=True, text=True, timeout=10)
    if result.returncode != 0:
        raise ShortcutError(result.stderr.strip() or f"gsettings {' '.join(args)} failed")
    return result.stdout.strip()


def parse_list(text: str) -> list[str]:
    """gsettings prints a string list as "['/a/', '/b/']" or "@as []"."""
    text = text.strip()
    if text.startswith("@as"):
        text = text[3:].strip()
    try:
        value = ast.literal_eval(text or "[]")
    except (ValueError, SyntaxError) as exc:
        raise ShortcutError(f"Unexpected shortcut list from GNOME: {text!r}") from exc
    return [str(v) for v in value]


def normalise(binding: str) -> str:
    binding = re.sub(r"<(ctrl|primary)>", "<control>", binding.strip(), flags=re.IGNORECASE)
    mods, key = re.findall(r"<[^>]+>", binding), re.sub(r"<[^>]+>", "", binding)
    return "".join(sorted(m.lower() for m in mods)) + key.lower()


def _who_uses(binding: str, run: Run) -> str | None:
    wanted = normalise(binding)
    for schema in TAKEN_SCHEMAS:
        try:
            listing = run(["list-recursively", schema])
        except ShortcutError:
            continue  # schema not on this system
        for line in listing.splitlines():
            parts = line.split(None, 2)
            if len(parts) == 3 and wanted in {normalise(b) for b in re.findall(r"'([^']*)'", parts[2])}:
                return f"{parts[0]} {parts[1]}"
    try:
        for entry in parse_list(run(["get", SCHEMA, LIST_KEY])):
            if entry == ENTRY:
                continue
            other = run(["get", f"{SCHEMA}.custom-keybinding:{entry}", "binding"]).strip("'")
            if other and normalise(other) == wanted:
                name = run(["get", f"{SCHEMA}.custom-keybinding:{entry}", "name"]).strip("'")
                return f"your custom shortcut {name!r}"
    except ShortcutError:
        pass
    return None


def install(binding: str, command: str, run: Run = gsettings) -> str:
    binding = binding.strip()
    if not _BINDING.fullmatch(binding):
        raise ShortcutError(f"{binding!r} isn't a shortcut GNOME understands. Use a modifier and a key, "
                            "e.g. '<Super>j' or '<Control><Alt>j'.")
    user = _who_uses(binding, run)
    if user:
        raise ShortcutError(f"{binding} is already used by {user}. Pick another, e.g. '<Super><Shift>j'.")
    entries = parse_list(run(["get", SCHEMA, LIST_KEY]))
    run(["set", ENTRY_SCHEMA, "name", NAME])
    run(["set", ENTRY_SCHEMA, "command", command])
    run(["set", ENTRY_SCHEMA, "binding", binding])
    if ENTRY not in entries:
        run(["set", SCHEMA, LIST_KEY, str(entries + [ENTRY])])
    return f"Shortcut set: {binding} asks Jarvis about your screen."


def remove(run: Run = gsettings) -> str:
    entries = parse_list(run(["get", SCHEMA, LIST_KEY]))
    if ENTRY in entries:
        run(["set", SCHEMA, LIST_KEY, str([e for e in entries if e != ENTRY])])
    for key in ("name", "command", "binding"):
        run(["reset", ENTRY_SCHEMA, key])
    return "Shortcut removed."


def current(run: Run = gsettings) -> str | None:
    if ENTRY not in parse_list(run(["get", SCHEMA, LIST_KEY])):
        return None
    return run(["get", ENTRY_SCHEMA, "binding"]).strip("'") or None


def jarvis_command() -> str:
    jarvis = shutil.which("jarvis") or str(Path.home() / ".local" / "bin" / "jarvis")
    return f"{jarvis} bubble --activate"


def main(argv: list[str], run: Run = gsettings) -> int:
    try:
        if not argv:
            binding = current(run)
            print(f"Shortcut: {binding}" if binding else
                  f"No shortcut yet. Set one with: jarvis bubble shortcut '{DEFAULT_BINDING}'")
        elif argv[0] == "off":
            print(remove(run))
        else:
            print(install(argv[0], jarvis_command(), run))
        return 0
    except ShortcutError as exc:
        print(exc, file=sys.stderr)
        return 1
    except FileNotFoundError:
        print("gsettings wasn't found: the shortcut needs GNOME.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
