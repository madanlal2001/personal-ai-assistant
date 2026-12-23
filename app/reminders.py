"""
Reminders while the chat is closed.

    python -m app.reminders              show any reminders that are due, then exit
    python -m app.reminders --install    check every minute (systemd user timer)
    python -m app.reminders --uninstall  stop checking

The check is small: it opens the database, shows due reminders as desktop
notifications and exits. It doesn't load the model or the search index,
and doesn't need the chat's single-copy lock, so it works while the chat
is open too (each reminder is claimed in the database, so it shows once).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from app.config import load_settings
from app.tasks import TaskStore, notify_desktop, reminder_text

UNIT_NAME = "jarvis-reminders"
PROJECT_DIR = Path(__file__).resolve().parent.parent


def check(db_path: str | None = None) -> int:
    """Show due reminders. Returns how many were shown."""
    store = TaskStore(db_path or load_settings().sqlite_db_path)
    due = store.claim_due_reminders()
    for task in due:
        text = reminder_text(task)
        if not notify_desktop("Jarvis", text):
            print(text)
    return len(due)


def unit_files(python: str = sys.executable, project: Path = PROJECT_DIR) -> dict[str, str]:
    service = f"""[Unit]
Description=Jarvis reminders: show due reminders as notifications

[Service]
Type=oneshot
WorkingDirectory={project}
ExecStart={python} -m app.reminders
"""
    timer = """[Unit]
Description=Check Jarvis reminders every minute

[Timer]
OnCalendar=*-*-* *:*:00
AccuracySec=5s
Persistent=false

[Install]
WantedBy=timers.target
"""
    return {f"{UNIT_NAME}.service": service, f"{UNIT_NAME}.timer": timer}


def _unit_dir() -> Path:
    config = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(config) / "systemd" / "user"


def _systemctl(*args: str) -> bool:
    try:
        return subprocess.run(["systemctl", "--user", *args], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def install() -> bool:
    folder = _unit_dir()
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in unit_files().items():
        (folder / name).write_text(text, encoding="utf-8")
    ok = _systemctl("daemon-reload") and _systemctl("enable", "--now", f"{UNIT_NAME}.timer")
    print("Reminders are on: checked every minute, even when the chat is closed." if ok else
          f"Wrote the timer to {folder}, but couldn't start it. Try: systemctl --user enable --now {UNIT_NAME}.timer")
    return ok


def uninstall() -> None:
    _systemctl("disable", "--now", f"{UNIT_NAME}.timer")
    for name in unit_files():
        (_unit_dir() / name).unlink(missing_ok=True)
    _systemctl("daemon-reload")
    print("Reminders are off while the chat is closed. The chat still shows them when it's open.")


def main(argv: list[str]) -> None:
    if argv[:1] == ["--install"]:
        install()
    elif argv[:1] == ["--uninstall"]:
        uninstall()
    elif not argv:
        check()
    else:
        print("usage: python -m app.reminders [--install | --uninstall]")
        sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
