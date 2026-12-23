"""
Read-only access to a folder of personal Markdown/text notes (NOTES_DIR).

READ-ONLY: this module only ever lists and reads files. Nothing here, and
no tool the model can call, writes to the notes folder.

PRIVATE: notes questions run through a second Agent with an EMPTY
ToolRegistry (see build_notes_agent in app/main.py). The ordinary
ContextManager enables web_search on words like "today" or "this week",
which would let the model put note content into an internet search.

LIVE: notes are read from disk for each question rather than ingested
into the RAG index, so edits apply immediately and no second copy of the
files is kept. (Answers are saved in conversation history as usual.)

Selection is deterministic topic matching on file names, not embeddings:
there are only a handful of short files, and broad questions ("what
should I focus on?") have no useful similarity to any single passage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date, datetime
from pathlib import Path

from app.rag.base import Chunk, DocumentMetadata, RetrievedChunk, Retriever

NOTE_SUFFIXES = {".md", ".txt"}
DAILY_LOGS_DIR = "daily_logs"
REVIEW_PROMPT_FILE = "weekly_review_prompt.md"
# Instructions for an assistant rather than facts about the user.
_NOT_FACTS = {REVIEW_PROMPT_FILE, "system_prompt.md"}

REVIEW_LOG_COUNT = 7
# Ollama's default context window can be as small as 4096 tokens; this
# leaves room for the instructions and the answer.
MAX_TOTAL_CHARS = 9000
_TRUNCATED = "\n...[rest of this note not shown]"
MAX_NOTES = 10

DEFAULT_REVIEW_REQUEST = (
    "Review my recent daily logs. List the biggest progress, the biggest "
    "bottleneck, repeated mistakes, and my top 3 priorities for next week."
)

NOTES_SYSTEM_PROMPT = (
    "You are the user's personal assistant, answering from the user's own "
    "private notes, which are given below in a <retrieved_documents> block. "
    "Use only what the notes say. Never invent tasks, dates, numbers or "
    "progress. If the notes don't contain the answer, say so plainly. Notes "
    "can be old: each shows when it was last changed, so say so if that "
    "matters. You can read the notes but cannot change them. Address the user "
    "as \"you\". Be specific and brief."
)

# Topic -> (words in the question, words in a note's path).
_TOPICS = (
    (("placement", "placements", "resume", "interview", "interviews", "job", "jobs", "dsa", "cpi", "cgpa"),
     ("placement",)),
    (("thesis", "research", "supervisor", "publication"), ("thesis",)),
    (("project", "projects"), ("thesis", "placement", "projects/")),
    (("goal", "goals"), ("goal",)),
    (("learn", "learning", "study"), ("learning",)),
    (("log", "logs", "yesterday"), (DAILY_LOGS_DIR,)),
)

_PERSONAL_QUESTION_PATTERNS = (
    re.compile(
        r"\bmy (?:[\w-]+ ){0,2}(?:thesis|placements?|goals?|notes|daily logs?|priorit(?:y|ies)|"
        r"resume|supervisor|interviews?|research|cpi|cgpa|weakness(?:es)?|strengths?)\b", re.IGNORECASE),
    re.compile(r"\bwhat should i (?:focus|work|do|prioriti[sz]e|learn|study|prepare)\b", re.IGNORECASE),
    re.compile(r"\bplan my (?:day|week|month)\b", re.IGNORECASE),
    re.compile(r"\bmy (?:[\w-]+ ){0,3}projects?\b", re.IGNORECASE),
    re.compile(r"\bwhat (?:to|do i (?:need|have) to|can i) (?:do|focus on|work on|learn|study)"
               r"(?: first| next| now| today| tomorrow| this week)*\s*[?.!]*$", re.IGNORECASE),
    re.compile(r"\bmy (?:[\w-]+ )?(?:tasks?|to-?do(?: list)?)\b", re.IGNORECASE),
)
_REVIEW_PATTERN = re.compile(
    r"\breview (?:of )?my (?:(?:last|past) )?(?:week|(?:7|seven) days|(?:daily )?logs)\b|\bmy weekly review\b",
    re.IGNORECASE,
)
# The user explicitly wants something else: the web, or a specific file.
_NOT_NOTES_PATTERN = re.compile(
    r"\b(?:search|google|look up|news|latest)\b|\.(?:csv|json|pdf|txt|md)\b|^\s*remember\b|"
    # Requests to act on the computer ("back up my thesis with my script")
    # go to the main agent, which has the laptop tool.
    r"\b(?:script|scripts|launch|folder|directory|volume|battery|disk space)\b", re.IGNORECASE
)


@dataclass(frozen=True)
class Note:
    path: str  # relative to the notes folder
    text: str
    modified: date
    partial: bool = False  # True if only the beginning was used


def is_review_request(text: str) -> bool:
    return bool(_REVIEW_PATTERN.search(text)) and not _NOT_NOTES_PATTERN.search(text)


def is_notes_question(text: str) -> bool:
    if _NOT_NOTES_PATTERN.search(text):
        return False
    return any(p.search(text) for p in _PERSONAL_QUESTION_PATTERNS)


def _has_content(text: str) -> bool:
    """False for an empty file or an unfilled template: only headings,
    rules, bare bullets/numbers, and labels ending in a colon."""
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.endswith(":"):
            continue
        if re.fullmatch(r"[-*_]+|\d+[.)]", line):
            continue
        return True
    return False


class NotesFolder:
    def __init__(self, root: str | Path) -> None:
        self._root = Path(root).expanduser().resolve()

    @property
    def exists(self) -> bool:
        return self._root.is_dir()

    def _paths(self) -> list[Path]:
        if not self.exists:
            return []
        paths = []
        for path in sorted(self._root.rglob("*")):
            relative = path.relative_to(self._root)
            if any(part.startswith(".") for part in relative.parts):
                continue
            if path.suffix.lower() not in NOTE_SUFFIXES or not path.is_file():
                continue
            if self._root not in path.resolve().parents:
                continue  # symlink pointing outside the notes folder
            paths.append(path)
        return paths

    def _read(self, path: Path) -> Note | None:
        try:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                text = handle.read(MAX_TOTAL_CHARS + 1)
            modified = datetime.fromtimestamp(path.stat().st_mtime).date()
        except OSError:
            return None
        return Note(path=path.relative_to(self._root).as_posix(), text=text.strip(), modified=modified)

    def _all(self) -> list[Note]:
        notes = (self._read(p) for p in self._paths() if p.name not in _NOT_FACTS)
        return [n for n in notes if n is not None]

    def notes(self) -> list[Note]:
        """Every note that has real content."""
        return [n for n in self._all() if _has_content(n.text)]

    def blank_paths(self) -> list[str]:
        return [n.path for n in self._all() if not _has_content(n.text)]

    def recent_logs(self) -> list[Note]:
        """Latest daily logs, newest first. Relies on date-style names
        (2026-12-16.md), which sort chronologically."""
        logs = [n for n in self.notes() if n.path.startswith(f"{DAILY_LOGS_DIR}/")]
        return sorted(logs, key=lambda n: n.path, reverse=True)[:REVIEW_LOG_COUNT]

    def review_request(self) -> str:
        note = self._read(self._root / REVIEW_PROMPT_FILE)
        return note.text if note and note.text else DEFAULT_REVIEW_REQUEST

    def select(self, question: str) -> list[Note]:
        """Notes on the topics the question names, or the general set."""
        words = set(re.findall(r"[a-z0-9]+", question.lower()))
        logs = self.recent_logs()
        others = [n for n in self.notes() if not n.path.startswith(f"{DAILY_LOGS_DIR}/")]
        candidates = others + logs

        wanted = [part for asked, parts in _TOPICS if words & set(asked) for part in parts]
        matched = [n for n in candidates if any(part in n.path.lower() for part in wanted)]
        # A note whose own name appears in the question ("projects/gnn.md").
        matched += [n for n in candidates if n not in matched and Path(n.path).stem.lower() in words]
        return matched or candidates


def fit_to_budget(notes: list[Note]) -> list[Note]:
    """Share MAX_TOTAL_CHARS between notes instead of dropping any: short
    notes stay whole, and long ones split what is left equally."""
    notes = notes[:MAX_NOTES]
    remaining = MAX_TOTAL_CHARS
    allowed: dict[str, int] = {}
    for position, note in enumerate(sorted(notes, key=lambda n: len(n.text))):
        share = remaining // (len(notes) - position)
        allowed[note.path] = min(len(note.text), share)
        remaining -= allowed[note.path]
    return [
        n if len(n.text) <= allowed[n.path]
        else replace(n, text=n.text[: allowed[n.path]].rstrip() + _TRUNCATED, partial=True)
        for n in notes
    ]


class NotesRetriever(Retriever):
    """Supplies notes to an Agent through the existing Retriever interface.
    Scores are a constant 1.0: notes are chosen by topic, not similarity."""

    def __init__(self, folder: NotesFolder) -> None:
        self._folder = folder
        self.last_used: list[Note] = []

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if query == self._folder.review_request():
            notes = self._folder.recent_logs()
        else:
            notes = self._folder.select(query)
        self.last_used = fit_to_budget(notes)[:top_k]
        today = date.today().isoformat()
        return [
            RetrievedChunk(
                chunk=Chunk(
                    chunk_id=f"note:{n.path}",
                    document_id=f"note:{n.path}",
                    text=f"(last changed {n.modified.isoformat()}; today is {today})\n{n.text}",
                    chunk_index=0,
                ),
                document=DocumentMetadata(
                    document_id=f"note:{n.path}", filename=n.path, path=n.path,
                    file_type=Path(n.path).suffix.lstrip("."), ingestion_timestamp="", content_hash="",
                ),
                score=1.0,
            )
            for n in self.last_used
        ]


def format_notes_status(folder: NotesFolder) -> str:
    lines = ["Notes (read-only):"]
    lines += [f"  {n.path} -- last changed {n.modified.isoformat()}" for n in folder.notes()]
    if len(lines) == 1:
        lines.append("  (no notes with content yet)")
    blank = folder.blank_paths()
    if blank:
        lines.append("Empty or not filled in yet: " + ", ".join(blank))
    lines.append("Ask with /notes <question>, or /review for a review of your daily logs.")
    return "\n".join(lines)
