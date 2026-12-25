"""A multiplexing gateway loads the same plugins once per served profile: unchanged source is compiled
once and an unchanged manifest text parsed once per process; an edit is picked up."""

from __future__ import annotations

import sys

from hermes_cli import plugins_loader, plugins_manifest


def test_loading_a_package_again_compiles_only_changed_source(tmp_path, monkeypatch):
    (tmp_path / "__init__.py").write_text("from .part import VALUE\n", encoding="utf-8")
    (tmp_path / "part.py").write_text("VALUE = 1\n", encoding="utf-8")
    compiled: list[str] = []
    real = plugins_loader._PackageSource.source_to_code

    def counting(self, data, path, *args, **kwargs):
        compiled.append(str(path).rsplit("/", 1)[-1].rsplit("\\", 1)[-1])
        return real(self, data, path, *args, **kwargs)

    monkeypatch.setattr(plugins_loader._PackageSource, "source_to_code", counting)
    name = "hermes_plugins.compile_once_probe"
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    try:
        assert plugins_loader.load_package(tmp_path, name).VALUE == 1
        first = plugins_loader.load_package(tmp_path, name)
        assert first.VALUE == 1 and sorted(compiled) == ["__init__.py", "part.py"]

        (tmp_path / "part.py").write_text("VALUE = 2\n", encoding="utf-8")  # same size, maybe same tick
        compiled.clear()
        second = plugins_loader.load_package(tmp_path, name)
        assert second is not first and second.VALUE == 2 and compiled == ["part.py"]
    finally:
        plugins_loader._evict_modules(name)


def test_a_manifest_text_is_parsed_once(monkeypatch):
    parsed: list[str] = []
    real = plugins_manifest.yaml.text_load
    monkeypatch.setattr(plugins_manifest.yaml, "text_load", lambda text: parsed.append(text) or real(text))
    text = "name: parse-once-probe\nversion: 1.10\n"

    assert plugins_manifest.declared_version(text) == plugins_manifest.declared_version(text) == "1.10"
    assert plugins_manifest.declared_version(text.replace("1.10", "1.20")) == "1.20"
    assert len(parsed) == 2
