"""
Screen helper: ask Jarvis about what is on the screen.

Optional and separate from the rest of Jarvis:
- image.py     checks an image (type, size) without extra libraries
- ask.py       ScreenAssistant: one screenshot + a question -> the vision model
               (server side, runs in the .venv with the chat)
- capture.py   ScreenAccess gate + screenshot through the desktop portal
               (bubble side, runs under the system python with GTK)

Rules: a screenshot is taken only when the user asks for
it, the image stays in memory only, and screen chats are kept out of the
diary and long-term memory unless SCREEN_TO_MEMORY is on.

This module must import nothing: the bubble imports it under the system
python, which doesn't have the .venv packages.
"""

SCREEN_TAG = "[screen] "  # marks screen questions and answers in the chat history


def is_screen_message(text: str) -> bool:
    return text.startswith(SCREEN_TAG)
