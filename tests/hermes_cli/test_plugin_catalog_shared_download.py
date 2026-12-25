"""Gateway start with expired catalog caches: the served profiles share one download, and the kill list,
``force`` and invalidation keep working."""

from __future__ import annotations

import json
import os
import time

import pytest

from hermes_cli import plugin_catalog as pc


def _doc(removed=()):
    return {"entries": [], "removed": [{"name": n} for n in removed]}


class Server:
    def __init__(self):
        self.doc = _doc(["bad"])
        self.requests = 0

    def download(self, _httpx):
        self.requests += 1
        if self.doc is None:
            raise OSError("down")
        return json.dumps(self.doc).encode()


@pytest.fixture
def server(monkeypatch):
    fake = Server()
    monkeypatch.setattr(pc, "_download_live_catalog", fake.download)
    monkeypatch.setattr(pc, "_live_fetch_failed_until", 0.0)
    monkeypatch.setattr(pc, "_last_download", None, raising=False)  # one test = one process start
    monkeypatch.setattr(pc, "_invalidated_caches", set(), raising=False)
    return fake


@pytest.fixture
def homes(tmp_path, monkeypatch):
    """Three homes whose cached copy is seven hours old; calling the fixture makes one current."""
    old = time.time() - 7 * 3600
    paths = []
    for name in "abc":
        path = tmp_path / name / "cache" / "plugin-catalog.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(_doc()), encoding="utf-8")
        os.utime(path, (old, old))
        paths.append(path)

    def use(index):
        monkeypatch.setenv("HERMES_HOME", str(paths[index].parent.parent))
        return paths[index]

    return use


def test_stale_profiles_share_one_download(server, homes):
    for index in range(3):
        path = homes(index)
        assert pc.fetch_live_catalog()["removed"] == [{"name": "bad"}]
        assert json.loads(path.read_text(encoding="utf-8"))["removed"] == [{"name": "bad"}]
        assert pc.find_removed("bad") is not None and pc.cached_removed_entries()[-1].name == "bad"
    assert server.requests == 1
    # A copy is as old as the download, never younger.
    assert homes(2).stat().st_mtime == pytest.approx(homes(0).stat().st_mtime, abs=0.01)


def test_force_and_invalidation_still_download(server, homes):
    homes(0)
    pc.fetch_live_catalog()
    homes(1)
    pc.fetch_live_catalog(force=True)
    assert server.requests == 2

    server.doc = _doc(["bad", "worse"])
    path = homes(2)
    pc.invalidate_live_cache_for_home(path.parent.parent)
    assert len(pc.fetch_live_catalog()["removed"]) == 2 and server.requests == 3


def test_a_failed_download_is_tried_once_for_all_profiles(server, homes):
    server.doc = None
    for index in range(3):
        homes(index)
        assert pc.fetch_live_catalog() == _doc()
    assert server.requests == 1


def test_an_old_or_rewritten_download_is_not_shared(server, homes, monkeypatch):
    first = homes(0)
    pc.fetch_live_catalog()
    first.write_text(json.dumps(_doc(["other"])), encoding="utf-8")  # someone else's write since
    homes(1)
    pc.fetch_live_catalog()
    assert server.requests == 2
    real = time.monotonic
    monkeypatch.setattr(pc.time, "monotonic", lambda: real() + 3600)
    homes(2)
    pc.fetch_live_catalog()
    assert server.requests == 3


def test_the_offline_kill_list_parses_equal_copies_once_and_sees_every_rewrite(homes, monkeypatch):
    monkeypatch.setattr(pc, "_live_removed", {}, raising=False)
    parsed = []
    real = json.loads

    def loads(text, *args, **kwargs):
        parsed.append(len(text))
        return real(text, *args, **kwargs)

    monkeypatch.setattr(pc.json, "loads", loads)

    def live_names():
        return [entry.name for entry in pc.cached_removed_entries()[len(pc.load_removed_list()):]]

    for index in range(3):
        homes(index).write_text(json.dumps(_doc(["bad"])), encoding="utf-8")
    for index in (0, 1, 2, 0):
        homes(index)
        assert live_names() == ["bad"]
        pc.cached_removed_entries()[-1].name = "changed by a caller"
    assert len(parsed) == 1

    # Same size, same mtime: only the content tells that the list changed.
    path = homes(1)
    stat = path.stat()
    path.write_text(json.dumps(_doc(["evl"])), encoding="utf-8")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert live_names() == ["evl"]
    homes(0)
    assert live_names() == ["bad"]
    for broken in ("[1]", "{", "\ufeff"):
        path.write_text(broken, encoding="utf-8")
        homes(1)
        assert live_names() == []
    path.unlink()
    assert live_names() == []
