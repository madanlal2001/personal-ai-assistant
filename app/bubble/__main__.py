"""python3 -m app.bubble [--activate | --quit]   (normally: jarvis bubble)

Uses the system python3 (it has GTK 3). --activate is what the keyboard
shortcut runs: it takes a screenshot and opens the panel of the running
bubble (or starts one)."""

import os
import sys


def main() -> int:
    # X11 through XWayland: the only way GNOME lets a window stay on top.
    # Must be set before GTK starts.
    os.environ.setdefault("GDK_BACKEND", "x11")
    try:
        from app.bubble.ui import run
    except (ImportError, ValueError) as exc:
        print(f"The bubble needs GTK 3 for the system python (python3-gi, gir1.2-gtk-3.0): {exc}",
              file=sys.stderr)
        return 1
    return run(sys.argv)


if __name__ == "__main__":
    sys.exit(main())
