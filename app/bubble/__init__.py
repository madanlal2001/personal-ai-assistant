"""
The Jarvis bubble: a small always-on-top button that stays with you in
any app. Click it to chat with Jarvis; press the shortcut (or "Look at my
screen") to ask about what is on the screen.

Runs under the system python (it has GTK 3), separately from the chat
server, which it talks to over 127.0.0.1 (app/web.py). If the bubble
fails, terminal and window Jarvis are not affected.

- client.py      HTTP calls to the chat server (standard library only)
- controller.py  what the bubble does, without GTK (tested)
- ui.py          the GTK windows (thin; checked by hand)
- shortcut.py    the GNOME keyboard shortcut
"""
