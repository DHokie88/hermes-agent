"""Which ``.env`` and ``config.yaml`` writes make a home's prepared scope stale (``agent.prepared_scopes``).

A write to a named profile's own file retires only the scopes built from that file. Every other write
retires all of them: the root and launch homes' files, a file reached through a symlink, any other
path, a write published to the process environment, and a writer that cannot name what it changed.

A file is known by its directory's identity and name, so another spelling of a home is the same file; by
its path as given and resolved, so is one made again there; and by its own identity, so is one shared by
bind mount and rewritten in place.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Optional

from hermes_constants import get_default_hermes_root, get_process_hermes_home, get_routing_process_hermes_home

_LOCK = threading.Lock()
_latest = 0  # the number of the newest write; numbers are never reused
_shared = 0  # the newest write that retires every home
_files: dict[tuple, int] = {}  # file identity -> the newest write to it
_FILES_MAX = 4096  # every atomic write adds the new file's identity

# (file identities, or None when the home's files cannot be identified; (shared, newest to any of them))
Generation = tuple[Optional[tuple], tuple[int, int]]


def _identities(path: str) -> list[tuple]:
    """The keys *path* is known by, symlinks followed. ``OSError`` when its directory cannot be read."""
    real = os.path.realpath(path)
    parent = os.stat(os.path.dirname(real))
    # The paths too: a profile deleted or renamed and made again is a new directory at the same path, and
    # a symlink replaced by a file or directory of its own is known only by the path before resolving it.
    keys: list[tuple] = [(parent.st_dev, parent.st_ino, os.path.basename(real).casefold()), (os.path.normcase(real),),
                         (os.path.normcase(os.path.abspath(path)),)]
    try:
        own = os.stat(real)
    except FileNotFoundError:
        return keys
    return [*keys, (own.st_dev, own.st_ino)]


def _private_keys(path: str | os.PathLike[str]) -> Optional[list[tuple]]:
    """The keys of *path* when it is a named profile's own ``.env`` or ``config.yaml``, reached by no
    symlink below the Hermes root; ``None`` for a file other homes may read."""
    written = os.path.abspath(path)
    home, name = os.path.split(written)
    profiles, profile = os.path.split(home)
    root = os.path.abspath(get_default_hermes_root())
    if name not in (".env", "config.yaml") or profiles != os.path.join(root, "profiles"):
        return None
    if profile.startswith("."):  # a staging tree, published under a profile's name by a rename
        return None
    if os.path.realpath(written) != os.path.join(os.path.realpath(root), "profiles", profile, name):
        return None
    launch = {os.path.realpath(get_process_hermes_home()), os.path.realpath(get_routing_process_hermes_home())}
    if os.path.realpath(home) in launch:  # its values are in the process environment every home sees
        return None
    try:
        if os.stat(written).st_nlink > 1:  # another home may hold the same file
            return None
    except FileNotFoundError:
        pass
    except OSError:
        return None
    try:
        return _identities(written)
    except OSError:
        return None


def note_write(path: str | os.PathLike[str] | None) -> None:
    """A writer changed *path*, or (``None``) something it cannot name. Call it after the write."""
    global _latest, _shared
    keys = None if path is None else _private_keys(path)
    with _LOCK:
        _latest += 1
        if keys is None:
            _shared = _latest
        else:
            _files.update(dict.fromkeys(keys, _latest))
            if len(_files) > _FILES_MAX:  # forgetting one number could revive a record it retired: retire them all
                _files.clear()
                _shared = _latest


def _marks(keys: Optional[tuple]) -> tuple[int, int]:
    with _LOCK:
        newest = _latest if keys is None else max((_files.get(key, 0) for key in keys), default=0)
        return _shared, newest


def write_generation(home: Path | str) -> Generation:
    """The state of *home*'s ``.env`` and ``config.yaml`` as far as this process has written them.
    Take it BEFORE reading them; :func:`unwritten_since` then needs no file system call."""
    try:
        keys = tuple(key for name in (".env", "config.yaml")
                     for key in _identities(os.path.join(os.path.expanduser(home), name)))
    except OSError:
        keys = None
    return keys, _marks(keys)


def unwritten_since(generation: Generation) -> bool:
    keys, marks = generation
    return _marks(keys) == marks
