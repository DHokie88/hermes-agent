"""Profiles hold their own copies of one plugin: equal files are compiled once, and each copy keeps its own path."""

from __future__ import annotations

import inspect
import traceback

from hermes_cli import plugins_loader

SOURCE = '''
class Tool:
    def run(self):
        def inner():
            raise ValueError("boom")
        return inner()
'''


def _copy(root, name, source):
    folder = root / name / "shared_code_plugin"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "__init__.py").write_text(source, encoding="utf-8")
    return folder


def _frames(module):
    try:
        module.Tool().run()
    except ValueError as exc:
        return [frame.filename for frame in traceback.extract_tb(exc.__traceback__)][1:]
    raise AssertionError("the plugin did not run")


def test_equal_copies_compile_once_and_name_their_own_file(tmp_path, monkeypatch):
    compiled = []
    real = plugins_loader._PackageSource.source_to_code

    def source_to_code(self, data, path, *args, **kwargs):
        compiled.append(path)
        return real(self, data, path, *args, **kwargs)

    monkeypatch.setattr(plugins_loader._PackageSource, "source_to_code", source_to_code)
    name = "shared_code_plugin_under_test"
    try:
        for profile in ("a", "b"):
            folder = _copy(tmp_path, profile, SOURCE)
            module = plugins_loader.load_package(folder, name)
            own = str(folder / "__init__.py")
            assert _frames(module) == [own, own]
            assert inspect.getsourcefile(module.Tool.run) == own
        assert len(compiled) == 1

        # One profile's edited copy is its own code; the other copy keeps the old one.
        module = plugins_loader.load_package(_copy(tmp_path, "b", SOURCE + "EDITED = True\n"), name)
        assert module.EDITED and len(compiled) == 2
        module = plugins_loader.load_package(tmp_path / "a" / "shared_code_plugin", name)
        assert not hasattr(module, "EDITED") and len(compiled) == 2
    finally:
        plugins_loader._evict_modules(name)
