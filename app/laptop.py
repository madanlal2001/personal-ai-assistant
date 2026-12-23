"""
Laptop control: open apps, folders, files and websites, find files, show
system status, check the GPU machine, set the volume, lock the screen, and
run the user's own scripts.

Safety rules (all enforced here, in code, not left to the model):
- Apps: only installed desktop apps (their .desktop entries) can be opened.
- Files and folders: only inside the home folder, never hidden ones
  (.ssh, .config, ...), and never anything executable (scripts, programs,
  .desktop files), so "opening" a file can't run it.
- Websites: only http and https.
- Scripts: only those the user listed in data/laptop_scripts.json, and only
  after the user answers "yes". The model can ask for a script to run, but
  the confirmation is checked here, from the user's own reply.
- Nothing here deletes, moves or changes files.

Common requests ("open chrome", "open my downloads folder", "volume 30",
"is the GPU busy?") are understood by code, without the model, so they are
instant. The same actions are offered to the model as the `laptop` tool
for anything phrased differently.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus, urlparse

from app.tools.base import Tool, ToolResult

CONFIRM_SECONDS = 300          # a "yes" must come within 5 minutes
SCRIPT_TIMEOUT_SECONDS = 300
SCRIPT_OUTPUT_CHARS = 2000
MAX_SCAN_ENTRIES = 60_000      # file search stops after this many entries
MAX_SCAN_DEPTH = 6
SKIP_DIRS = {"node_modules", "__pycache__", "site-packages", "venv", ".venv", "snap", "Trash", "miniconda3",
             "anaconda3", "miniforge3", "conda", "go", "R", "include", "dist-packages", "build", "target"}
FILE_SUFFIXES = {"md", "txt", "pdf", "csv", "json", "doc", "docx", "ppt", "pptx", "xls", "xlsx", "png", "jpg",
                 "jpeg", "ipynb", "tex", "bib", "zip", "mp4", "mp3", "odt", "html", "log", "yaml", "yml"}
BLOCKED_SUFFIXES = {".desktop", ".sh", ".bash", ".run", ".bin", ".appimage", ".exe", ".deb", ".rpm",
                    ".jar", ".py", ".pl", ".rb", ".service", ".so"}
YES = {"yes", "y", "yes please", "yeah", "yep", "ok", "okay", "sure", "do it", "go ahead", "run it", "confirm"}
NO = {"no", "n", "nope", "cancel", "stop", "don't", "dont", "no thanks", "never mind", "nevermind"}

WEBSITES = {
    "youtube": "https://www.youtube.com", "gmail": "https://mail.google.com", "mail": "https://mail.google.com",
    "google": "https://www.google.com", "github": "https://github.com", "linkedin": "https://www.linkedin.com",
    "whatsapp": "https://web.whatsapp.com", "whatsapp web": "https://web.whatsapp.com",
    "google drive": "https://drive.google.com", "drive": "https://drive.google.com",
    "google calendar": "https://calendar.google.com", "calendar": "https://calendar.google.com",
    "google maps": "https://maps.google.com", "maps": "https://maps.google.com",
    "chatgpt": "https://chatgpt.com", "wikipedia": "https://en.wikipedia.org", "amazon": "https://www.amazon.in",
    "netflix": "https://www.netflix.com", "google scholar": "https://scholar.google.com",
    "scholar": "https://scholar.google.com", "overleaf": "https://www.overleaf.com",
    "leetcode": "https://leetcode.com", "stack overflow": "https://stackoverflow.com",
}
SEARCH_URLS = {
    "google": "https://www.google.com/search?q={}", "youtube": "https://www.youtube.com/results?search_query={}",
    "github": "https://github.com/search?q={}", "wikipedia": "https://en.wikipedia.org/w/index.php?search={}",
    "amazon": "https://www.amazon.in/s?k={}", "scholar": "https://scholar.google.com/scholar?q={}",
    "google scholar": "https://scholar.google.com/scholar?q={}", "maps": "https://www.google.com/maps/search/{}",
}
APP_ALIASES = {"vs code": "code", "vscode": "code", "visual studio code": "code", "chrome": "google chrome",
               "browser": "web browser", "file manager": "files", "explorer": "files", "nautilus": "files",
               "calculator": "calculator", "text editor": "text editor", "terminal": "terminal"}


# -- desktop apps -----------------------------------------------------------------

@dataclass
class App:
    id: str          # desktop file name without .desktop, used by gtk-launch
    name: str
    generic: str = ""
    keywords: str = ""


def _application_dirs() -> list[Path]:
    data_home = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local/share")
    data_dirs = os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share"
    dirs = [data_home] + data_dirs.split(":") + ["/var/lib/snapd/desktop", "/var/lib/flatpak/exports/share",
                                                  str(Path.home() / ".local/share/flatpak/exports/share")]
    seen, result = set(), []
    for d in dirs:
        path = Path(d) / "applications"
        if path not in seen and path.is_dir():
            seen.add(path)
            result.append(path)
    return result


def _read_desktop_entry(path: Path) -> App | None:
    fields, in_entry = {}, False
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        line = line.strip()
        if line.startswith("["):
            in_entry = line == "[Desktop Entry]"
            continue
        if in_entry and "=" in line:
            key, _, value = line.partition("=")
            fields.setdefault(key.strip(), value.strip())
    if fields.get("Type") != "Application" or fields.get("NoDisplay") == "true" or fields.get("Hidden") == "true":
        return None
    if not fields.get("Name") or not fields.get("Exec"):
        return None
    return App(path.stem, fields["Name"], fields.get("GenericName", ""), fields.get("Keywords", ""))


def installed_apps(dirs: list[Path] | None = None) -> list[App]:
    apps: dict[str, App] = {}
    for folder in dirs if dirs is not None else _application_dirs():
        for path in sorted(folder.glob("*.desktop")):
            if path.stem not in apps:  # the user's own entries come first and win
                app = _read_desktop_entry(path)
                if app:
                    apps[path.stem] = app
    return list(apps.values())


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()


def match_apps(query: str, apps: list[App]) -> list[App]:
    """Apps matching a spoken name, best first: exact name, then the name
    starting with it, then all its words in the name, generic name
    ("web browser") or keywords."""
    q = _norm(APP_ALIASES.get(_norm(query), query))
    if not q:
        return []
    words = set(q.split())
    tiers: list[list[App]] = [[], [], [], []]
    for app in apps:
        name, generic, keys = _norm(app.name), _norm(app.generic), _norm(app.keywords)
        if q in (name, _norm(app.id), _norm(app.id.split(".")[-1])):
            tiers[0].append(app)
        elif name.startswith(q + " ") or name.endswith(" " + q):
            tiers[1].append(app)
        elif words <= set(name.split()):
            tiers[2].append(app)
        elif q == generic or words <= set(generic.split()) or (len(q) > 3 and q in keys.split(" ")):
            tiers[3].append(app)
    for tier in tiers:
        if tier:
            return tier
    return []


# -- files and folders -------------------------------------------------------------

def _is_hidden(path: Path, home: Path) -> bool:
    try:
        parts = path.relative_to(home).parts
    except ValueError:
        return True
    return any(p.startswith(".") for p in parts)


def safe_to_open(path: Path, home: Path | None = None) -> str | None:
    """None if the path may be opened, otherwise the reason it may not."""
    home = (home or Path.home()).resolve()
    try:
        path = path.expanduser().resolve()
    except OSError:
        return "that path can't be read"
    if path != home and home not in path.parents:
        return "only files and folders inside your home folder can be opened"
    if _is_hidden(path, home):
        return "hidden files and folders (like .ssh or .config) are not opened"
    if not path.exists():
        return "it doesn't exist"
    if path.is_file():
        if path.suffix.lower() in BLOCKED_SUFFIXES or os.access(path, os.X_OK):
            return "it's a program or script, and opening it could run it"
    return None


def user_folders() -> dict[str, Path]:
    """Standard folders: Downloads, Documents, Desktop, ... and home."""
    names = {"DOWNLOAD": "downloads", "DOCUMENTS": "documents", "DESKTOP": "desktop", "MUSIC": "music",
             "PICTURES": "pictures", "VIDEOS": "videos"}
    folders = {"home": Path.home(), "home folder": Path.home()}
    for key, name in names.items():
        path = None
        if shutil.which("xdg-user-dir"):
            try:
                out = subprocess.run(["xdg-user-dir", key], capture_output=True, text=True, timeout=5).stdout.strip()
                path = Path(out) if out else None
            except (OSError, subprocess.TimeoutExpired):
                path = None
        path = path or Path.home() / name.capitalize()
        if path.is_dir() and path != Path.home():
            folders[name] = path
    return folders


def find_paths(query: str, home: Path | None = None, kind: str = "any", limit: int = 10,
               exact_only: bool = False) -> list[Path]:
    """Files or folders in the home folder whose name matches the query.
    Exact names come first, then names containing every word."""
    home = (home or Path.home()).resolve()
    q = _norm(query)
    words = q.split()
    if not words:
        return []
    exact, partial, scanned = [], [], 0
    started = time.monotonic()
    for root, dirs, files in os.walk(home):
        depth = len(Path(root).relative_to(home).parts)
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS and depth < MAX_SCAN_DEPTH]
        entries = []
        if kind in ("any", "folder"):
            entries += [(d, True) for d in dirs]
        if kind in ("any", "file"):
            entries += [(f, False) for f in files if not f.startswith(".")]
        for name, _ in entries:
            scanned += 1
            stem = _norm(Path(name).stem if not name.startswith(".") else name)
            full = _norm(name)
            if q in (stem, full):
                exact.append(Path(root) / name)
            elif not exact_only and all(w in full for w in words):
                partial.append(Path(root) / name)
        if scanned > MAX_SCAN_ENTRIES or time.monotonic() - started > 4 or (exact_only and len(exact) >= limit):
            break
    exact.sort(key=lambda p: (len(p.parts), str(p)))
    partial.sort(key=lambda p: (len(p.parts), str(p)))
    return (exact + partial)[:limit]


def _short(path: Path) -> str:
    home = Path.home()
    try:
        return "~/" + str(path.relative_to(home)) if path != home else "~"
    except ValueError:
        return str(path)


# -- system status -----------------------------------------------------------------

def _gb(n: float) -> str:
    return f"{n / 1024 ** 3:.1f} GB"


def system_status() -> str:
    lines = []
    load1, _, _ = os.getloadavg()
    cpus = os.cpu_count() or 1
    lines.append(f"CPU: {min(100, round(100 * load1 / cpus))}% busy ({cpus} threads)")
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, value = line.partition(":")
            info[key] = int(value.split()[0]) * 1024
        total, available = info["MemTotal"], info["MemAvailable"]
        lines.append(f"Memory: {_gb(total - available)} used of {_gb(total)} ({_gb(available)} free)")
    except (OSError, KeyError, ValueError):
        pass
    for label, path in (("Disk", "/"), ("Home disk", str(Path.home()))):
        usage = shutil.disk_usage(path)
        line = f"{label}: {_gb(usage.free)} free of {_gb(usage.total)}"
        if label == "Home disk" and os.stat(path).st_dev == os.stat("/").st_dev:
            continue
        lines.append(line)
    battery = _battery()
    lines.append(battery or "Battery: none (desktop PC or not reported)")
    try:
        seconds = float(Path("/proc/uptime").read_text().split()[0])
        hours, minutes = divmod(int(seconds // 60), 60)
        lines.append(f"Running for: {hours // 24} days {hours % 24} h {minutes} min" if hours >= 24
                     else f"Running for: {hours} h {minutes} min")
    except (OSError, ValueError):
        pass
    return "\n".join(lines)


def _battery() -> str | None:
    for supply in Path("/sys/class/power_supply").glob("*"):
        try:
            if (supply / "type").read_text().strip() != "Battery":
                continue
            capacity = (supply / "capacity").read_text().strip()
            status = (supply / "status").read_text().strip().lower()
            return f"Battery: {capacity}% ({status})"
        except OSError:
            continue
    return None


GPU_QUERY = (
    "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu "
    "--format=csv,noheader,nounits; echo ---; "
    "for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do "
    "echo \"$(ps -o user= -p $p) $(ps -o comm= -p $p) $(nvidia-smi --query-compute-apps=pid,used_memory "
    "--format=csv,noheader,nounits | grep \"^$p,\" | cut -d, -f2)\"; done"
)


def gpu_status(host: str, run=subprocess.run) -> str:
    """GPU use on the GPU machine, over SSH, read-only. Who is using it too."""
    if not host:
        return "No GPU machine is set. Add GPU_HOST=<ssh name> to .env."
    try:
        result = run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, GPU_QUERY],
            capture_output=True, text=True, timeout=25)
    except (OSError, subprocess.TimeoutExpired):
        return f"Couldn't reach {host} (timed out). Are you on the lab network?"
    if result.returncode != 0 or "---" not in result.stdout:
        return f"Couldn't read the GPU on {host}: {(result.stderr or result.stdout).strip()[:200] or 'no answer'}"
    gpus, _, procs = result.stdout.partition("---")
    lines = [f"GPU on {host}:"]
    for row in gpus.strip().splitlines():
        parts = [p.strip() for p in row.split(",")]
        if len(parts) == 5:
            name, util, used, total, temp = parts
            lines.append(f"  {name}: {util}% busy, memory {int(used) / 1024:.1f} of {int(total) / 1024:.1f} GB, {temp}°C")
    users = [p.split() for p in procs.strip().splitlines() if p.strip()]
    if users:
        lines.append("  In use by:")
        for parts in users:
            user, command = (parts + ["?", "?"])[:2]
            memory = f", {int(parts[2]) / 1024:.1f} GB" if len(parts) > 2 and parts[2].isdigit() else ""
            lines.append(f"    {user} ({command}{memory})")
    else:
        lines.append("  No programs are using it.")
    return "\n".join(lines)


# -- volume and screen -------------------------------------------------------------------

def get_volume(run=subprocess.run) -> str:
    try:
        out = run(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"], capture_output=True,
                             text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    m = re.search(r"([\d.]+)", out)
    level = f"{round(float(m.group(1)) * 100)}%" if m else "unknown"
    return level + (" (muted)" if "MUTED" in out else "")


def set_volume(change: str, run=subprocess.run) -> str:
    """change: a number 0-100, "up", "down", "mute" or "unmute"."""
    if run is subprocess.run and not shutil.which("wpctl"):
        return "Volume control needs wpctl (PipeWire), which isn't installed."
    sink = "@DEFAULT_AUDIO_SINK@"
    change = change.strip().lower().rstrip("%")
    if change in ("mute", "unmute"):
        cmd = ["wpctl", "set-mute", sink, "1" if change == "mute" else "0"]
    elif change in ("up", "down"):
        cmd = ["wpctl", "set-volume", "-l", "1.0", sink, "10%+" if change == "up" else "10%-"]
    elif change.isdigit() and 0 <= int(change) <= 100:
        cmd = ["wpctl", "set-volume", sink, f"{int(change)}%"]
    else:
        return "Say a volume from 0 to 100, or up, down, mute or unmute."
    try:
        run(cmd, capture_output=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return "Couldn't change the volume."
    return f"Volume is now {get_volume(run)}."


# -- the user's scripts ---------------------------------------------------------------

@dataclass
class Script:
    name: str
    command: str
    folder: str = ""
    background: bool = False
    about: str = ""


def load_scripts(path: Path) -> list[Script]:
    """data/laptop_scripts.json, for example:
    {"backup": {"command": "bash ~/bin/backup.sh", "about": "back up my thesis"},
     "screening": {"command": "python screen.py", "folder": "~/thesis/code", "background": true}}"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    scripts = []
    for name, entry in data.items() if isinstance(data, dict) else []:
        if isinstance(entry, str):
            entry = {"command": entry}
        if isinstance(entry, dict) and entry.get("command"):
            scripts.append(Script(name, str(entry["command"]), str(entry.get("folder", "")),
                                  bool(entry.get("background", False)), str(entry.get("about", ""))))
    return scripts


# -- the controller -------------------------------------------------------------------

@dataclass
class Pending:
    description: str
    action: Any
    created: float = field(default_factory=time.monotonic)


class Laptop:
    def __init__(self, scripts_file: str | Path = "data/laptop_scripts.json", gpu_host: str = "",
                 log_dir: str | Path = "data/script_logs", launcher=None, runner=None) -> None:
        self.scripts_file = Path(scripts_file)
        self.gpu_host = gpu_host
        self.log_dir = Path(log_dir)
        self.pending: Pending | None = None
        self._apps: list[App] | None = None
        # Starts a program detached from the assistant; replaceable in tests.
        self._launch = launcher or _launch_detached
        # Runs a short command and waits for it (volume, lock, GPU check); replaceable in tests.
        self.run = runner or subprocess.run

    @property
    def apps(self) -> list[App]:
        if self._apps is None:
            self._apps = installed_apps()
        return self._apps

    # opening things

    def open_app(self, name: str) -> tuple[bool, str]:
        matches = match_apps(name, self.apps)
        if not matches:
            return False, f"I couldn't find an installed app called \"{name}\"."
        if len(matches) > 1 and len({_norm(a.name) for a in matches}) > 1:
            names = ", ".join(sorted({a.name for a in matches})[:6])
            return False, f"Several apps match \"{name}\": {names}. Which one?"
        app = matches[0]
        if not shutil.which("gtk-launch"):
            return False, "Opening apps needs gtk-launch, which isn't installed."
        self._launch(["gtk-launch", app.id])
        return True, f"Opened {app.name}."

    def open_path(self, path: Path) -> tuple[bool, str]:
        problem = safe_to_open(path)
        if problem:
            return False, f"I won't open {_short(path)}: {problem}."
        self._launch(["xdg-open", str(path.expanduser().resolve())])
        kind = "folder" if path.is_dir() else "file"
        return True, f"Opened the {kind} {_short(path.expanduser().resolve())}."

    def open_named_path(self, name: str, kind: str = "any", exact_only: bool = False) -> tuple[bool, str]:
        folders = user_folders()
        key = _norm(name).removesuffix(" folder").strip()
        if kind in ("any", "folder") and key in folders:
            return self.open_path(folders[key])
        found = [p for p in find_paths(name, kind=kind, exact_only=exact_only) if safe_to_open(p) is None]
        if not found:
            what = {"folder": "folder", "file": "file"}.get(kind, "file or folder")
            return False, f"I couldn't find a {what} called \"{name}\" in your home folder."
        exact = [p for p in found if _norm(p.stem) == _norm(name) or _norm(p.name) == _norm(name)]
        choices = exact or found
        if len(choices) > 1:
            listing = "\n".join(f"  {_short(p)}" for p in choices[:6])
            return False, f"I found several. Which one?\n{listing}\nSay \"open\" and the full path."
        return self.open_path(choices[0])

    def open_website(self, target: str) -> tuple[bool, str]:
        target = target.strip()
        url = WEBSITES.get(_norm(target))
        if url is None:
            candidate = target if re.match(r"^https?://", target, re.I) else "https://" + target
            parsed = urlparse(candidate)
            if parsed.scheme not in ("http", "https") or not re.match(r"^[\w.-]+\.[a-z]{2,}(:\d+)?$", parsed.netloc, re.I):
                return False, f"\"{target}\" doesn't look like a website address."
            url = candidate
        self._launch(["xdg-open", url])
        return True, f"Opened {url}."

    def search_site(self, site: str, query: str) -> tuple[bool, str]:
        pattern = SEARCH_URLS.get(_norm(site))
        if pattern is None:
            return False, f"I can search {', '.join(sorted(SEARCH_URLS))}."
        url = pattern.format(quote_plus(query.strip()))
        self._launch(["xdg-open", url])
        return True, f"Searching {site.strip().title()} for \"{query.strip()}\"."

    def open_anything(self, target: str, hint: str = "", verb: str = "open") -> tuple[bool, str] | None:
        """"open X": an app, a website, a standard folder, or a file/folder
        with exactly that name, in that order. "start X" only starts apps.
        None if nothing matched at all."""
        target = target.strip().strip("\"'")
        if hint == "folder":
            return self.open_named_path(target, "folder")
        if hint == "file":
            return self.open_named_path(target, "file")
        if target.startswith(("~", "/")):
            return self.open_path(Path(target))
        looks_like_file = "." in target and target.rsplit(".", 1)[-1].lower() in FILE_SUFFIXES
        if hint == "website" or (not looks_like_file and
                                 re.match(r"^(https?://)?[\w-]+(\.[\w-]+)*\.[a-z]{2,}(/\S*)?$", target, re.I)):
            return self.open_website(target)
        apps = match_apps(target, self.apps)
        exact_app = bool(apps) and _norm(apps[0].name) == _norm(APP_ALIASES.get(_norm(target), target))
        if exact_app or (apps and hint == "app"):
            return self.open_app(target)
        if verb == "start":
            return self.open_app(target) if apps else None
        if _norm(target) in WEBSITES:
            return self.open_website(target)
        if _norm(target).removesuffix(" folder").strip() in user_folders():
            return self.open_named_path(target, "folder")
        if apps:
            return self.open_app(target)
        if len(target.split()) <= 4 and find_paths(target, limit=1, exact_only=True):
            return self.open_named_path(target, exact_only=True)
        return None

    def find(self, name: str) -> str:
        found = [p for p in find_paths(name, limit=15) if not _is_hidden(p, Path.home().resolve())]
        if not found:
            return f"Nothing called \"{name}\" in your home folder."
        return "Found:\n" + "\n".join(f"  {_short(p)}{'/' if p.is_dir() else ''}" for p in found)

    def lock_screen(self) -> str:
        try:
            self.run(["loginctl", "lock-session"], capture_output=True, timeout=5, check=True)
            return "Screen locked."
        except (OSError, subprocess.SubprocessError):
            return "Couldn't lock the screen."

    # scripts, with confirmation

    def scripts(self) -> list[Script]:
        return load_scripts(self.scripts_file)

    def format_scripts(self) -> str:
        scripts = self.scripts()
        if not scripts:
            return (f"No scripts set up yet. List the ones I may run in {self.scripts_file}, for example:\n"
                    '{"backup": {"command": "bash ~/bin/backup.sh", "about": "back up my thesis"}}')
        lines = ["Scripts I can run (I always ask first):"]
        for s in scripts:
            lines.append(f"  {s.name}: {s.about or s.command}{' (runs in the background)' if s.background else ''}")
        return "\n".join(lines)

    def find_script(self, name: str) -> Script | None:
        q = _norm(name).removesuffix(" script").removeprefix("my ").removeprefix("the ").strip()
        for s in self.scripts():
            if _norm(s.name) == q:
                return s
        return None

    def ask_to_run(self, name: str) -> str:
        script = self.find_script(name)
        if script is None:
            names = ", ".join(s.name for s in self.scripts()) or "none set up yet (see /scripts)"
            return f"There's no script called \"{name}\". Scripts I can run: {names}."
        where = f" in {script.folder}" if script.folder else ""
        self.pending = Pending(f"run the script \"{script.name}\" ({script.command}{where})",
                               lambda: self.run_script(script))
        return f"Should I {self.pending.description}? Reply yes or no."

    def answer_pending(self, reply: str) -> str | None:
        """The user's answer to a question asked by ask_to_run. Returns the
        result, or None if there was nothing to confirm. Any other reply
        cancels the request, so an old question can't be confirmed later."""
        if self.pending is None:
            return None
        pending, self.pending = self.pending, None
        text = _norm(reply)
        if time.monotonic() - pending.created > CONFIRM_SECONDS:
            return f"That question timed out, so I didn't {pending.description}. Ask again if you still want it."
        if text in YES:
            return pending.action()
        if text in NO:
            return f"OK, I won't {pending.description}."
        return ""  # some other request: cancelled quietly, the caller answers it

    def run_script(self, script: Script) -> str:
        folder = Path(script.folder).expanduser() if script.folder else Path.home()
        if not folder.is_dir():
            return f"The folder {script.folder} doesn't exist."
        try:
            command = [os.path.expanduser(part) for part in shlex.split(script.command)]
        except ValueError as exc:
            return f"The command for \"{script.name}\" can't be read: {exc}"
        if script.background:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log = self.log_dir / f"{script.name}.log"
            with open(log, "w") as out:
                self._launch(command, cwd=str(folder), stdout=out)
            return f"Started \"{script.name}\" in the background. Its output goes to {log}."
        started = time.monotonic()
        try:
            result = self.run(command, cwd=folder, capture_output=True, text=True, timeout=SCRIPT_TIMEOUT_SECONDS)
        except FileNotFoundError:
            return f"Couldn't start \"{script.name}\": {command[0]} not found."
        except subprocess.TimeoutExpired:
            return (f"\"{script.name}\" was still running after {SCRIPT_TIMEOUT_SECONDS // 60} minutes, so I "
                    "stopped it. Set \"background\": true for long scripts.")
        output = (result.stdout + result.stderr).strip()
        if len(output) > SCRIPT_OUTPUT_CHARS:
            output = "..." + output[-SCRIPT_OUTPUT_CHARS:]
        status = "finished" if result.returncode == 0 else f"failed (exit code {result.returncode})"
        took = round(time.monotonic() - started, 1)
        return f"Ran \"{script.name}\": {status} in {took} s." + (f"\nOutput:\n{output}" if output else "")


def _launch_detached(command: list[str], cwd: str | None = None, stdout=None) -> None:
    subprocess.Popen(command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=stdout or subprocess.DEVNULL,
                     stderr=subprocess.STDOUT if stdout else subprocess.DEVNULL, start_new_session=True)


# -- plain English, without the model --------------------------------------------------

_POLITE = r"^(?:(?:hey\s+)?jarvis[,:]?\s+)?(?:please\s+|can you\s+|could you\s+|would you\s+)*"
_OPEN = re.compile(_POLITE + r"(open|launch|start|go to|bring up)\s+(?:up\s+)?(?:the\s+|my\s+|a\s+)?"
                   r"(.+?)(?:\s+(app|application|folder|directory|file|website|site|page))?\s*(?:for me)?\s*(?:please)?[.!?]?$",
                   re.IGNORECASE)
_SEARCH_SITE = (
    re.compile(_POLITE + r"(?:search|look up|find)\s+(.+?)\s+on\s+(youtube|google scholar|google|github|wikipedia|amazon|scholar|maps)[.!?]?$", re.I),
    re.compile(_POLITE + r"(?:search|look up)\s+(youtube|google scholar|google|github|wikipedia|amazon|scholar|maps)\s+for\s+(.+?)[.!?]?$", re.I),
)
_PLAY = re.compile(_POLITE + r"play\s+(.+?)\s+on\s+youtube[.!?]?$", re.I)
_FIND = re.compile(_POLITE + r"(?:find|locate|where(?:'s| is| are))\s+(?:my\s+|the\s+)?(?:file|files|folder|document)?\s*"
                   r"(?:named|called)?\s*(.+?)(?:\s+(?:file|files|folder))?\s*(?:on my (?:pc|laptop|computer))?\??$", re.I)
_SYSTEM = re.compile(_POLITE + r"(?:(?:show|check|what(?:'s| is))\s+(?:the\s+|my\s+)?)?"
                     r"(?:system status|pc status|laptop status|computer status|battery(?: level)?|disk space|"
                     r"storage|free space|ram|memory usage|cpu usage|how much (?:disk|space|storage|ram) .*)\s*\??$", re.I)
_GPU = (
    re.compile(_POLITE + r"(?:(?:show|check|what(?:'s| is))\s+(?:the\s+)?)?gpu(?:'s)?\s*(?:gpu\s*)?(?:status|usage|load)?\s*\??$", re.I),
    re.compile(r"^is\s+(?:the\s+)?gpu(?:'s gpu)?\s+(?:busy|free|in use|available)\s*\??$", re.I),
    re.compile(r"^who(?:'s| is)\s+using\s+(?:the\s+)?gpu\s*\??$", re.I),
)
_VOLUME = re.compile(_POLITE + r"(?:(?:set|turn|change)\s+(?:the\s+)?)?volume\s*(?:to\s+)?(up|down|\d{1,3}\s*%?)\s*[.!]?$|"
                     r"^(mute|unmute)(?:\s+(?:the\s+)?(?:volume|sound|audio))?[.!]?$", re.I)
_LOCK = re.compile(_POLITE + r"lock\s+(?:my\s+|the\s+)?(?:screen|pc|laptop|computer)[.!]?$", re.I)
_RUN = re.compile(_POLITE + r"run\s+(?:my\s+|the\s+)?(.+?)(?:\s+script)?[.!]?$", re.I)


def handle_laptop_language(text: str, laptop: Laptop) -> str | None:
    """Common laptop requests in plain English. Returns the reply, or None
    if the text isn't one (then the model answers)."""
    text = text.strip()
    for i, pattern in enumerate(_SEARCH_SITE):
        m = pattern.match(text)
        if m:
            query, site = (m.group(1), m.group(2)) if i == 0 else (m.group(2), m.group(1))
            return laptop.search_site(site, query)[1]
    m = _PLAY.match(text)
    if m:
        return laptop.search_site("youtube", m.group(1))[1]
    if _SYSTEM.match(text):
        return system_status()
    # The GPU machine's own name (GPU_HOST) works too: "is <name> busy?"
    gpu_text = (re.sub(rf"\b{re.escape(laptop.gpu_host)}\b", "gpu", text, flags=re.I)
                if laptop.gpu_host else text)
    if any(pattern.match(gpu_text) for pattern in _GPU):
        return gpu_status(laptop.gpu_host, laptop.run)
    m = _VOLUME.match(text)
    if m:
        return set_volume((m.group(1) or m.group(2)).replace(" ", ""), laptop.run)
    if _LOCK.match(text):
        return laptop.lock_screen()
    m = _RUN.match(text)
    if m and laptop.find_script(m.group(1)):
        return laptop.ask_to_run(m.group(1))
    m = _OPEN.match(text)
    if m:
        verb, target, hint = m.group(1).lower(), m.group(2), (m.group(3) or "").lower()
        hint = {"application": "app", "directory": "folder", "site": "website", "page": "website"}.get(hint, hint)
        result = laptop.open_anything(target, hint, verb)
        if result is not None:
            return result[1]
        # Only a short, clear "open X" / "launch X" gets a "not found"
        # answer; "start a new chat" and the like go on to the model.
        if verb in ("open", "launch") and len(target.split()) <= 4 and re.match(r"^[\w .'-]{1,40}$", target):
            return f"I couldn't find an app, website, folder or file called \"{target}\"."
        return None
    m = _FIND.match(text)
    if m and re.search(r"\b(file|files|folder|document)\b", text, re.I):
        return laptop.find(m.group(1))
    return None


# -- the tool the model can use ---------------------------------------------------------

class LaptopTool(Tool):
    def __init__(self, laptop: Laptop) -> None:
        self._laptop = laptop

    @property
    def name(self) -> str:
        return "laptop"

    @property
    def description(self) -> str:
        return (
            "Act on the user's computer. action: open_app, open_folder, open_file, open_website "
            "(target = name, path or site), search_web_page (target = youtube/google/..., query = words), "
            "find_files (target = name), system_status (CPU, RAM, disk), gpu_status (lab GPU), "
            "set_volume (target = 0-100/up/down/mute/unmute), lock_screen, list_scripts, "
            "run_script (target = script name; asks the user first). Can't delete or change files."
            + self._scripts_line()
        )

    def _scripts_line(self) -> str:
        scripts = self._laptop.scripts()
        if not scripts:
            return " The user has no scripts set up."
        return " The user's scripts: " + "; ".join(
            f"{s.name}{' (' + s.about + ')' if s.about else ''}" for s in scripts) + "."

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": [
                    "open_app", "open_folder", "open_file", "open_website", "search_web_page", "find_files",
                    "system_status", "gpu_status", "set_volume", "lock_screen", "list_scripts", "run_script"]},
                "target": {"type": "string", "description": "What to act on (see the actions)."},
                "query": {"type": "string", "description": "Search words, for search_web_page only."},
            },
            "required": ["action"],
        }

    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        action = arguments.get("action", "")
        target = str(arguments.get("target", "") or "").strip()
        laptop = self._laptop
        needs_target = {"open_app", "open_folder", "open_file", "open_website", "search_web_page",
                        "find_files", "set_volume", "run_script"}
        if action in needs_target and not target:
            return ToolResult(success=False, error=f"'{action}' needs a target.")
        if action == "open_app":
            ok, text = laptop.open_app(target)
        elif action in ("open_folder", "open_file"):
            kind = "folder" if action == "open_folder" else "file"
            ok, text = laptop.open_path(Path(target)) if target.startswith(("~", "/")) \
                else laptop.open_named_path(target, kind)
        elif action == "open_website":
            ok, text = laptop.open_website(target)
        elif action == "search_web_page":
            ok, text = laptop.search_site(target, str(arguments.get("query", "") or ""))
        elif action == "find_files":
            ok, text = True, laptop.find(target)
        elif action == "system_status":
            ok, text = True, system_status()
        elif action == "gpu_status":
            text = gpu_status(laptop.gpu_host, laptop.run)
            ok = not text.startswith("Couldn't")
        elif action == "set_volume":
            text = set_volume(target, laptop.run)
            ok = text.startswith("Volume is now")
        elif action == "lock_screen":
            text = laptop.lock_screen()
            ok = text == "Screen locked."
        elif action == "list_scripts":
            ok, text = True, laptop.format_scripts()
        elif action == "run_script":
            text = laptop.ask_to_run(target)
            ok = laptop.pending is not None
            if ok:
                text = (f"Not run yet: the user must confirm first. Ask them exactly: \"{text}\" "
                        "Don't say it ran.")
        else:
            return ToolResult(success=False, error=f"Unknown action '{action}'.")
        return ToolResult(success=ok, output=text, error=None if ok else text)
