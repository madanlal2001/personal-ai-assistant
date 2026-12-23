"""The GNOME shortcut (step 5) against a fake gsettings: the real desktop
settings are never read or changed by tests."""

import pytest

from app.bubble import shortcut
from app.bubble.shortcut import ENTRY, ENTRY_SCHEMA, LIST_KEY, SCHEMA, ShortcutError, install, main, parse_list, remove


@pytest.fixture(autouse=True)
def no_real_gsettings(monkeypatch):
    def refuse(args):
        raise AssertionError("a test tried to use the real gsettings")
    monkeypatch.setattr(shortcut, "gsettings", refuse)


class FakeGSettings:
    def __init__(self, custom=None, taken=None):
        self.values = {(SCHEMA, LIST_KEY): str(custom or []) if custom else "@as []"}
        self.taken = taken or {}  # schema -> listing text
        self.calls = []

    def __call__(self, args):
        self.calls.append(args)
        op = args[0]
        if op == "list-recursively":
            if args[1] not in self.taken:
                raise ShortcutError("No such schema")
            return self.taken[args[1]]
        if op == "get":
            return self.values.get((args[1], args[2]), "''")
        if op == "set":
            self.values[(args[1], args[2])] = args[3]
            return ""
        if op == "reset":
            self.values.pop((args[1], args[2]), None)
            return ""
        raise AssertionError(args)

    @property
    def entries(self):
        return parse_list(self.values[(SCHEMA, LIST_KEY)])


WM = ("org.gnome.desktop.wm.keybindings switch-windows ['<Alt>Tab']\n"
      "org.gnome.desktop.wm.keybindings minimize ['<Super>h']\n"
      "org.gnome.desktop.wm.keybindings hide-all ['<Control><Super>h']\n")
SHELL = "org.gnome.shell.keybindings toggle-application-view ['<Super>a']\n"


def test_parse_list_handles_both_formats():
    assert parse_list("@as []") == []
    assert parse_list("['/a/', '/b/']") == ["/a/", "/b/"]
    with pytest.raises(ShortcutError):
        parse_list("garbage[")


def test_install_adds_only_our_entry_and_keeps_others():
    g = FakeGSettings(custom=["/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/custom0/"],
                      taken={"org.gnome.desktop.wm.keybindings": WM})
    message = install("<Super>j", "/home/u/.local/bin/jarvis bubble --activate", g)
    assert "<Super>j" in message
    assert g.entries[0].endswith("custom0/") and g.entries[1] == ENTRY
    assert g.values[(ENTRY_SCHEMA, "binding")] == "<Super>j"
    assert g.values[(ENTRY_SCHEMA, "command")] == "/home/u/.local/bin/jarvis bubble --activate"


def test_install_twice_changes_the_key_without_duplicating():
    g = FakeGSettings()
    install("<Super>j", "cmd", g)
    install("<Super><Shift>j", "cmd", g)
    assert g.entries == [ENTRY]
    assert g.values[(ENTRY_SCHEMA, "binding")] == "<Super><Shift>j"


@pytest.mark.parametrize("binding", ["<Super>a", "<super>A", "<Super>h", "<Primary><Super>h"])
def test_keys_gnome_already_uses_are_refused(binding):
    g = FakeGSettings(taken={"org.gnome.desktop.wm.keybindings": WM, "org.gnome.shell.keybindings": SHELL})
    with pytest.raises(ShortcutError, match="already used"):
        install(binding, "cmd", g)
    assert g.entries == []


def test_another_custom_shortcut_with_the_same_key_is_refused():
    other = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/custom0/"
    g = FakeGSettings(custom=[other])
    g.values[(f"{SCHEMA}.custom-keybinding:{other}", "binding")] = "'<Super>j'"
    g.values[(f"{SCHEMA}.custom-keybinding:{other}", "name")] = "'Terminal'"
    with pytest.raises(ShortcutError, match="Terminal"):
        install("<Super>j", "cmd", g)


@pytest.mark.parametrize("binding", ["j", "Super+J", "<Super>", "<Super>jj", "<Evil>j", "<Super>j; rm -rf ~"])
def test_bad_bindings_are_refused(binding):
    g = FakeGSettings()
    with pytest.raises(ShortcutError, match="isn't a shortcut"):
        install(binding, "cmd", g)
    assert not any(c[0] == "set" for c in g.calls)


def test_remove_takes_out_only_ours():
    other = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/custom0/"
    g = FakeGSettings(custom=[other])
    install("<Super>j", "cmd", g)
    assert remove(g) == "Shortcut removed."
    assert g.entries == [other]
    assert (ENTRY_SCHEMA, "binding") not in g.values


def test_main_show_set_off(capsys):
    g = FakeGSettings()
    assert main([], g) == 0
    assert "No shortcut yet" in capsys.readouterr().out
    assert main(["<Super>j"], g) == 0
    assert "Shortcut set" in capsys.readouterr().out
    g.values[(ENTRY_SCHEMA, "binding")] = "'<Super>j'"
    assert main([], g) == 0
    assert "Shortcut: <Super>j" in capsys.readouterr().out
    assert main(["off"], g) == 0
    assert main(["nonsense"], g) == 1
    assert "isn't a shortcut" in capsys.readouterr().err


def test_the_shortcut_runs_the_activate_command(monkeypatch):
    monkeypatch.setattr(shortcut.shutil, "which", lambda name: "/home/u/.local/bin/jarvis")
    assert shortcut.jarvis_command() == "/home/u/.local/bin/jarvis bubble --activate"
