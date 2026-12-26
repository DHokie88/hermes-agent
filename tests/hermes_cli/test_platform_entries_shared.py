"""Gateway start looks for missing platform plugins once per served profile: the catalog is merged once per
unchanged content, and each profile still gets the answer of its own copy."""

from __future__ import annotations

import json
import os
import time

import pytest

from hermes_cli import catalog_platforms
from hermes_cli import plugin_catalog as pc


def _raw(name, env, **extra):
    return {"name": name, "repo": f"https://github.com/fx/{name}", "sha": "a" * 40, "description": "d",
            "maintainer": "m", "category": "platform", "capabilities": {"requires_env": [env]}, **extra}


@pytest.fixture
def merges(tmp_path, monkeypatch):
    """The in-tree catalog holds ``treechat``; the list grows by one for every whole-catalog merge."""
    tree = tmp_path / "plugin-catalog"
    tree.mkdir()
    (tree / "treechat.yaml").write_text(json.dumps(_raw("treechat", "TREE_TOKEN")), encoding="utf-8")
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tree)
    monkeypatch.setattr(pc, "_in_tree_catalog_time", None)
    monkeypatch.setattr(pc, "_last_download", None)
    monkeypatch.setattr(pc, "_platform_entries", {}, raising=False)  # one test = one process start
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    calls: list[int] = []
    real = pc.entries_from_live_payload
    monkeypatch.setattr(pc, "entries_from_live_payload", lambda data: calls.append(1) or real(data))
    return calls


@pytest.fixture
def pending(tmp_path, monkeypatch):
    """``pending(home name, document)``: the platform plugins that home has credentials for but not installed."""
    for name in ("CHAT_TOKEN", "OTHER_TOKEN", "TREE_TOKEN"):
        monkeypatch.delenv(name, raising=False)

    def run(name, *entries, age=0.0):
        home = tmp_path / name
        cache = home / "cache" / "plugin-catalog.json"
        cache.parent.mkdir(parents=True, exist_ok=True)
        (home / ".env").write_text("CHAT_TOKEN=a\nOTHER_TOKEN=b\nTREE_TOKEN=c\n", encoding="utf-8")
        cache.write_text(json.dumps({"entries": list(entries), "removed": []}), encoding="utf-8")
        os.utime(cache, (time.time() - age,) * 2)
        monkeypatch.setenv("HERMES_HOME", str(home))
        return catalog_platforms.pending_entries(home)

    return run


def test_profiles_with_the_same_catalog_share_one_merge(merges, pending):
    chat, tool = _raw("chat", "CHAT_TOKEN"), _raw("tool", "CHAT_TOKEN", category="tools")
    first = pending("a", chat, tool)
    first[0].capabilities.requires_env.append("SPOILED")  # one profile's change stays its own
    for name in ("b", "c", "d"):
        shared = pending(name, chat, tool)
        assert [(e.name, e.capabilities.requires_env) for e in shared] == [("chat", ["CHAT_TOKEN"])]
        shared[0].capabilities.requires_env.append("SPOILED")
    assert len(merges) == 1

    # A profile whose own copy differs gets its own answer, also right after the shared one.
    assert [e.name for e in pending("e", chat, _raw("other", "OTHER_TOKEN"))] == ["chat", "other"]
    assert [e.name for e in pending("f", chat, tool)] == ["chat"]


def test_one_pass_parses_the_dotenv_once(merges, pending, monkeypatch):
    """Each parse costs milliseconds; one per catalog entry and profile held a gateway start back."""
    from hermes_cli import env_loader

    parsed: list = []
    real = env_loader.resolve_home_dotenv
    monkeypatch.setattr(env_loader, "resolve_home_dotenv", lambda home, **kw: parsed.append(home) or real(home, **kw))
    entries = [_raw(name, "CHAT_TOKEN") for name in ("one", "two", "three")]
    assert [e.name for e in pending("a", *entries)] == ["one", "two", "three"]
    assert len(parsed) == 1

    # Per pass and per home: a later pass reads what the files hold then, another home its own.
    home = parsed[0]
    (home / ".env").write_text("OTHER_TOKEN=b\n", encoding="utf-8")
    assert catalog_platforms.pending_entries(home) == []
    assert [e.name for e in pending("b", *entries)] == ["one", "two", "three"]
    assert parsed[1:] == [home, home.parent / "b"]


def test_a_later_pass_reads_the_managed_env_anew(merges, pending, tmp_path, monkeypatch):
    """The administrator's layer changes on its own: what one pass parsed is gone with that pass."""
    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.delenv("POLICY_TOKEN", raising=False)
    entry = _raw("policy", "POLICY_TOKEN")
    assert pending("a", entry) == []
    (managed / ".env").write_text("POLICY_TOKEN=x\n", encoding="utf-8")
    assert [e.name for e in pending("a", entry)] == ["policy"]
    (managed / ".env").write_text("POLICY_TOKEN=\n", encoding="utf-8")
    assert pending("a", entry) == []


def test_profiles_with_alternating_catalogs_merge_each_content_once(merges, pending):
    """Profiles that downloaded at different times hold different publications, in any order."""
    chat, other = _raw("chat", "CHAT_TOKEN"), _raw("other", "OTHER_TOKEN")
    for name in ("a", "b", "c"):
        assert [e.name for e in pending(f"{name}1", chat)] == ["chat"]
        assert [e.name for e in pending(f"{name}2", chat, other)] == ["chat", "other"]
    assert len(merges) == 2


def test_a_changed_in_tree_entry_is_seen(merges, pending, monkeypatch):
    monkeypatch.setattr(pc, "_in_tree_catalog_time", time.time())  # the checkout is newer than the document
    tree_file = pc.get_catalog_dir() / "treechat.yaml"
    published = _raw("treechat", "TREE_TOKEN", sha="b" * 40)

    def shas(name):
        document = {"entries": [published], "removed": [], "generated_at": "2020-01-01T00:00:00Z"}
        pending(name)
        cache = pc._live_cache_path()
        cache.write_text(json.dumps(document), encoding="utf-8")
        return [e.sha for e in catalog_platforms.pending_entries(cache.parent.parent)]

    assert shas("a") == ["a" * 40]
    tree_file.write_text(json.dumps(_raw("treechat", "TREE_TOKEN", sha="c" * 40)), encoding="utf-8")  # same size
    assert shas("b") == ["c" * 40]


def test_an_in_tree_stand_in_is_not_kept(merges, pending, monkeypatch):
    """A fresh copy nothing can read, and no download: the in-tree answer stands in, and the next
    profile asks the network again."""
    def offline(_httpx):
        raise OSError("offline")

    monkeypatch.setattr(pc, "_download_live_catalog", offline)
    monkeypatch.setattr(pc, "_live_fetch_failed_until", 0.0)
    home = pc.get_catalog_dir().parent / "a"
    pending("a")
    cache = home / "cache" / "plugin-catalog.json"
    cache.write_text("not a document", encoding="utf-8")
    assert [e.name for e in catalog_platforms.pending_entries(home)] == ["treechat"]

    fetched = json.dumps({"entries": [_raw("other", "OTHER_TOKEN")], "removed": []}).encode()
    monkeypatch.setattr(pc, "_download_live_catalog", lambda _httpx: fetched)
    monkeypatch.setattr(pc, "_live_fetch_failed_until", 0.0)  # the failure window has passed
    cache.write_text("not a document", encoding="utf-8")
    assert [e.name for e in catalog_platforms.pending_entries(home)] == ["other"]


def test_an_expired_copy_is_never_answered_from_the_kept_entries(merges, pending, monkeypatch):
    chat = _raw("chat", "CHAT_TOKEN")
    assert [e.name for e in pending("a", chat)] == ["chat"]
    fetched = json.dumps({"entries": [_raw("other", "OTHER_TOKEN")], "removed": []}).encode()
    downloads: list[int] = []
    monkeypatch.setattr(pc, "_download_live_catalog", lambda _httpx: downloads.append(1) or fetched)
    monkeypatch.setattr(pc, "_live_fetch_failed_until", 0.0)
    for name in ("b", "c", "d"):
        assert [e.name for e in pending(name, chat, age=7 * 3600)] == ["other"]
    assert len(downloads) == 1
    assert len(merges) == 3  # the first copy, the download, and the first profile that took it over
