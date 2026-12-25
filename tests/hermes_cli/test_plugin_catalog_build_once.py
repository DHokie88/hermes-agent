"""A multiplexing gateway asks for the catalog once per served profile: entries are built once per unchanged
content, and one profile's changes to them stay its own."""

from __future__ import annotations

import dataclasses
import json

import pytest

from hermes_cli import plugin_catalog as pc

SHA = "a" * 40


def _raw(name, **extra):
    return {"name": name, "repo": f"https://github.com/fx/{name}", "sha": SHA, "description": "d",
            "maintainer": "m", "platforms": ["linux"], "known_issues": ["k"],
            "capabilities": {"requires_env": ["A"]}, **extra}


def _write(directory, name, **extra):
    (directory / f"{name}.yaml").write_text(json.dumps(_raw(name, **extra)), encoding="utf-8")


@pytest.fixture
def built(monkeypatch):
    names: list[str] = []
    real = pc.entry_from_mapping
    monkeypatch.setattr(pc, "entry_from_mapping",
                        lambda data, label: names.append(data["name"]) or real(data, label))
    return names


def _spoil(entry):
    entry.title = "changed"
    entry.platforms.append("changed")
    entry.known_issues.clear()
    entry.screenshots.append("changed")
    entry.capabilities.requires_env.append("changed")


def _assert_untouched(entry):
    assert (entry.title, entry.platforms, entry.known_issues, entry.screenshots,
            entry.capabilities.requires_env) == ("", ["linux"], ["k"], [], ["A"])


def test_in_tree_entries_are_built_once_per_file_version(tmp_path, built):
    _write(tmp_path, "one")
    _write(tmp_path, "two")
    first = pc.load_catalog(tmp_path)
    _spoil(first[0])
    second = pc.load_catalog(tmp_path)
    assert sorted(built) == ["one", "two"]
    _assert_untouched(second[0])

    built.clear()
    _write(tmp_path, "two", description="e")  # same size, maybe same tick
    assert [e.description for e in pc.load_catalog(tmp_path)] == ["d", "e"] and built == ["two"]


def test_live_entries_are_built_once_per_document(tmp_path, monkeypatch, built):
    monkeypatch.setattr(pc, "load_catalog", lambda catalog_dir=None: [])
    doc = {"entries": [_raw("one")], "removed": []}
    homes = [tmp_path / "a", tmp_path / "b"]
    for home in homes:
        (home / "cache").mkdir(parents=True)
        (home / "cache" / "plugin-catalog.json").write_text(json.dumps(doc), encoding="utf-8")

    def entries(home):
        monkeypatch.setenv("HERMES_HOME", str(home))
        return pc.load_catalog_cached()

    _spoil(entries(homes[0])[0])
    _assert_untouched(entries(homes[1])[0])
    _assert_untouched(entries(homes[0])[0])
    assert built == ["one"]

    doc["entries"] = [_raw("one", description="e")]
    (homes[1] / "cache" / "plugin-catalog.json").write_text(json.dumps(doc), encoding="utf-8")
    assert entries(homes[1])[0].description == "e" and built == ["one", "one"]


def test_no_mutable_field_is_shared_between_callers(tmp_path):
    _write(tmp_path, "one")
    a, b = pc.load_catalog(tmp_path)[0], pc.load_catalog(tmp_path)[0]
    for left, right in ((a, b), (a.capabilities, b.capabilities)):
        for f in dataclasses.fields(left):
            value = getattr(left, f.name)
            if isinstance(value, (list, dict, set, pc.CatalogCapabilities)):
                assert value is not getattr(right, f.name), f.name
