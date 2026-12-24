"""Route-scoped read_file caps (candidate t_d5be2c6b): synthetic fixtures only.

Covers the isolated candidate end to end without touching real worker sessions
or private material:

* the route registry and explicit selection (simulated route selection);
* the capped pagination walk — line-boundary deferral, mid-line splits of a
  line longer than the cap (no silent loss, no infinite loop), resume
  offsets, Unicode cluster safety;
* the read_file_tool integration — the selected route is capped and lossless,
  while every non-target route (no selection, unregistered selection, other
  routes, the profile-wide config budget) keeps the legacy behaviour.
"""

import json
import threading
import unicodedata

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tools.builtin.files import route_read_caps as rrc
from tools.builtin.files import tool as file_tools
from tools.builtin.files import tracking
from tools.builtin.files.tool import read_file_tool


def _j(raw: str) -> dict:
    return json.loads(raw)


def _bind_local(monkeypatch, tmp_path):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))


def _numbered(lines) -> str:
    return "\n".join(f"{i + 1}|{ln}" for i, ln in enumerate(lines))


@pytest.fixture(autouse=True)
def _clean_route_registry():
    """Keep the candidate's module-level registry clean across tests."""
    rrc.clear_route_read_caps()
    rrc.select_read_route(None)
    yield
    rrc.clear_route_read_caps()
    rrc.select_read_route(None)


# ---------------------------------------------------------------------------
# Registry and explicit route selection (simulated route selection)
# ---------------------------------------------------------------------------

def test_registry_validation():
    with pytest.raises(ValueError):
        rrc.register_route_read_cap("", 500)
    with pytest.raises(ValueError):
        rrc.register_route_read_cap("   ", 500)
    for bad in (rrc.MIN_ROUTE_CAP_CHARS - 1, 0, -5):
        with pytest.raises(ValueError):
            rrc.register_route_read_cap("t5e-bad", bad)
    for bad in (True, "500", 4.5, None):
        with pytest.raises(ValueError):
            rrc.register_route_read_cap("t5e-bad", bad)
    assert rrc.register_route_read_cap("t5e-ok", 500) == 500
    assert rrc.registered_route_read_caps() == {"t5e-ok": 500}
    assert rrc.route_read_cap_for("t5e-ok") == 500
    assert rrc.route_read_cap_for("t5e-missing") is None
    assert rrc.unregister_route_read_cap("t5e-ok") is True
    assert rrc.unregister_route_read_cap("t5e-ok") is False


def test_selection_semantics():
    default = lambda: 100_000
    rrc.register_route_read_cap("t5e-sel", 400)
    # No selection: the legacy budget, untouched.
    assert rrc.route_cap_active() is False
    assert rrc.resolve_read_cap_chars(default) == 100_000
    # Explicit selection of a registered route: its cap wins.
    rrc.select_read_route("t5e-sel")
    assert rrc.route_cap_active() is True
    assert rrc.resolve_read_cap_chars(default) == 400
    # A selection without a registration is inert.
    rrc.select_read_route("t5e-unknown")
    assert rrc.route_cap_active() is False
    assert rrc.resolve_read_cap_chars(default) == 100_000
    # The context manager scopes selection and resets even on exception.
    rrc.select_read_route(None)
    with rrc.read_route("t5e-sel"):
        assert rrc.resolve_read_cap_chars(default) == 400
    assert rrc.active_read_route() is None
    with pytest.raises(RuntimeError):
        with rrc.read_route("t5e-sel"):
            raise RuntimeError("boom")
    assert rrc.active_read_route() is None
    rrc.select_read_route(None)
    assert rrc.active_read_route() is None


def test_route_selection_does_not_leak_across_threads():
    rrc.register_route_read_cap("t5e-thread-a", 200)
    rrc.register_route_read_cap("t5e-thread-b", 300)
    observed = {}

    def worker(slot, rid):
        with rrc.read_route(rid):
            observed[slot] = (rrc.active_read_route(),
                              rrc.resolve_read_cap_chars(lambda: 100_000))

    threads = [threading.Thread(target=worker, args=(c, f"t5e-thread-{c}"))
               for c in "ab"]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert observed == {"a": ("t5e-thread-a", 200), "b": ("t5e-thread-b", 300)}
    assert rrc.active_read_route() is None  # the main context never saw either route


def test_coerce_char_offset():
    assert rrc.coerce_char_offset(5) == 5
    assert rrc.coerce_char_offset(-3) == 0
    assert rrc.coerce_char_offset("7") == 7
    assert rrc.coerce_char_offset("12") == 12
    assert rrc.coerce_char_offset("x") == 0
    assert rrc.coerce_char_offset(None) == 0
    assert rrc.coerce_char_offset(True) == 0  # bools are not positions
    assert rrc.coerce_char_offset(3.9) == 3


# ---------------------------------------------------------------------------
# The capped pagination walk (unit level, no I/O)
# ---------------------------------------------------------------------------

def test_paginator_fits_is_identity():
    content = _numbered(["alpha", "beta", "gamma"])
    page = rrc.paginate_capped_page(content, 1, 500)
    assert page.content == content
    assert page.truncated is False
    assert page.next_offset == 4 and page.next_char_offset == 0
    assert page.wrapped_line is None and page.continued is False


def test_paginator_empty_content():
    page = rrc.paginate_capped_page("", 1, 500)
    assert page.content == "" and page.truncated is False
    assert page.next_offset == 1 and page.lines_served == 0


def test_paginator_line_boundary_deferral():
    lines = ["x" * 100] * 10
    content = _numbered(lines)
    page = rrc.paginate_capped_page(content, 1, 250)
    assert len(page.content) <= 250
    assert page.truncated is True
    assert page.next_char_offset == 0 and page.wrapped_line is None
    served = page.content.count("\n") + 1
    assert served >= 2
    # The deferred line starts fresh: the cursor moves to it at char 0.
    assert page.next_offset == served + 1


def test_paginator_long_line_lossless_and_terminates():
    body = "Z" * 5000
    content = _numbered([body, "tail-line"])
    cap = 200
    collected: dict[int, list[str]] = {}
    offset, char_off, steps = 1, 0, 0
    while True:
        steps += 1
        assert steps <= 200, "pagination did not terminate"
        page = rrc.paginate_capped_page(content, offset, cap, char_off)
        assert len(page.content) <= cap
        for row in page.content.split("\n"):
            if not row:
                continue
            num, _, b = row.partition("|")
            collected.setdefault(int(num), []).append(b)
        if not page.truncated:
            break
        new_off, new_co = page.next_offset, page.next_char_offset
        assert (new_off, new_co) > (offset, char_off), "cursor did not advance"
        offset, char_off = new_off, new_co
    assert "".join(collected[1]) == body          # nothing silently lost
    assert "".join(collected[2]) == "tail-line"
    assert steps >= 25                            # 5000 chars at <=~198/page


def test_paginator_mid_line_absolute_positions():
    body = "Q" * 1000
    content = _numbered([body])
    cap = 300
    offset, char_off, steps = 1, 0, 0
    positions = []
    while steps < 50:
        steps += 1
        page = rrc.paginate_capped_page(content, offset, cap, char_off)
        assert len(page.content) <= cap
        if not page.truncated:
            break
        assert page.wrapped_line == 1
        positions.append(page.next_char_offset)
        offset, char_off = page.next_offset, page.next_char_offset
    # Pure-ASCII body: every mid-line page carries the same chunk size, and the
    # resume positions are absolute character positions inside the line.
    chunk = cap - len("1|")
    assert positions == [chunk * i for i in range(1, len(positions) + 1)]
    assert positions == sorted(set(positions))


def test_paginator_resume_edge_cases():
    # A resume past the end of the only line: the line is fully served.
    page = rrc.paginate_capped_page(_numbered(["short"]), 1, 500, char_offset=99)
    assert page.content == "" and page.truncated is False
    assert page.next_offset == 2
    # A resume whose first row's gutter does not match the offset is ignored,
    # not applied to the wrong line.
    page = rrc.paginate_capped_page("5|payload", 3, 500, char_offset=2)
    assert page.content == "5|payload" and page.continued is False
    # The cap floor protects progress.
    with pytest.raises(ValueError):
        rrc.paginate_capped_page("1|x", 1, rrc.MIN_ROUTE_CAP_CHARS - 1)


# ---------------------------------------------------------------------------
# Unicode cluster safety
# ---------------------------------------------------------------------------

_CLUSTER_FIXTURES = {
    "family_zwj": "\U0001F468\u200D\U0001F469\u200D\U0001F467",
    "flag_pair": "\U0001F1EC\U0001F1E7",
    "heart_vs16": "\u2764\uFE0F",
    "hand_skin_tone": "\U0001F590\U0001F3FD",
    "combining_acute": "e\u0301",
}


def test_cluster_safe_cut_rules():
    body = ("A" * 40 + _CLUSTER_FIXTURES["family_zwj"] + "B" * 20
            + _CLUSTER_FIXTURES["flag_pair"] + "C" * 20
            + _CLUSTER_FIXTURES["heart_vs16"] + "D" * 20
            + _CLUSTER_FIXTURES["hand_skin_tone"] + "E" * 20
            + _CLUSTER_FIXTURES["combining_acute"] + "F" * 40)
    for budget in range(1, len(body) + 1):
        k = rrc._cluster_safe_cut(body, budget)
        assert 1 <= k <= min(budget, len(body))
        if k > 1:
            assert rrc._cut_safe(body, k), f"budget {budget}: cut at {k} split a cluster"


def test_clusters_never_split_across_pages():
    body = ("A" * 60 + _CLUSTER_FIXTURES["family_zwj"] + "B" * 30
            + _CLUSTER_FIXTURES["flag_pair"] + "C" * 30
            + _CLUSTER_FIXTURES["heart_vs16"] + "D" * 30
            + _CLUSTER_FIXTURES["hand_skin_tone"] + "E" * 30
            + _CLUSTER_FIXTURES["combining_acute"] + "F" * 60)
    content = _numbered([body])
    cap = 90
    pages = []
    offset, char_off, steps = 1, 0, 0
    while steps < 50:
        steps += 1
        page = rrc.paginate_capped_page(content, offset, cap, char_off)
        assert len(page.content) <= cap
        pages.append(page.content)
        if not page.truncated:
            break
        offset, char_off = page.next_offset, page.next_char_offset
    for name, cluster in _CLUSTER_FIXTURES.items():
        assert any(cluster in page for page in pages), f"{name} was split across pages"
    rebuilt = "".join(ln.split("|", 1)[1] for page in pages
                      for ln in page.split("\n") if "|" in ln)
    assert rebuilt == body  # cluster safety never costs losslessness


# ---------------------------------------------------------------------------
# Property: lossless, bounded pagination for synthetic content
# ---------------------------------------------------------------------------

@settings(max_examples=40, deadline=None)
@given(
    line_lens=st.lists(st.integers(min_value=0, max_value=700), min_size=1, max_size=10),
    cap=st.integers(min_value=rrc.MIN_ROUTE_CAP_CHARS, max_value=650),
    unicode_mode=st.booleans(),
)
def test_hypothesis_pagination_lossless_and_bounded(line_lens, cap, unicode_mode):
    def mk(n):
        if not unicode_mode:
            return "x" * n
        return ("漢" * (n // 4)) + ("e\u0301" * 2) + ("\U0001F680" * 2) + ("y" * (n % 5))

    lines = [mk(n) for n in line_lens]
    numbered = _numbered(lines)
    collected: dict[int, list[str]] = {}
    offset, char_off, steps = 1, 0, 0
    bound = len(numbered) + len(lines) + 5
    while True:
        steps += 1
        assert steps <= bound, "pagination exceeded the termination bound"
        page = rrc.paginate_capped_page(numbered, offset, cap, char_off)
        assert len(page.content) <= cap
        for row in page.content.split("\n"):
            if not row:
                continue
            num, _, b = row.partition("|")
            collected.setdefault(int(num), []).append(b)
        if not page.truncated:
            break
        new_off, new_co = page.next_offset, page.next_char_offset
        assert (new_off, new_co) > (offset, char_off)
        offset, char_off = new_off, new_co
    assert {n: "".join(collected[n]) for n in sorted(collected)} == \
        {i + 1: ln for i, ln in enumerate(lines)}


# ---------------------------------------------------------------------------
# End-to-end through read_file_tool: target route capped and lossless
# ---------------------------------------------------------------------------

def test_e2e_target_route_capped_and_lossless(monkeypatch, tmp_path):
    _bind_local(monkeypatch, tmp_path)
    rrc.register_route_read_cap("t5e2c6b-private", 600)
    target = tmp_path / "many_lines.txt"
    lines = [f"line-{i:03d} " + "payload" * 8 for i in range(1, 41)]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with rrc.read_route("t5e2c6b-private"):
        first = _j(read_file_tool(str(target), task_id="t5e-main"))
    assert first.get("error") is None, first
    assert first.get("route_capped") is True
    assert first.get("read_route") == "t5e2c6b-private"
    assert len(first["content"]) <= 600
    assert first.get("truncated") is True and first.get("truncated_by") == "bytes"
    assert first.get("next_offset", 0) > 1 and first.get("next_char_offset") == 0
    assert "offset=" in first.get("hint", "")
    other = tmp_path / "none.txt"
    other.write_text("x\n", encoding="utf-8")
    plain_other = _j(read_file_tool(str(other), task_id="t5e-x"))
    assert "route_capped" not in plain_other  # no selection outside the route scope

    # Walk to EOF under the route and reconstruct the file exactly.
    collected: dict[int, list[str]] = {}
    offset, char_off, steps = 1, 0, 0
    with rrc.read_route("t5e2c6b-private"):
        while steps < 100:
            steps += 1
            page = _j(read_file_tool(str(target), offset=offset, limit=2000,
                                     char_offset=char_off, task_id="t5e-walk"))
            assert not page.get("error"), page
            assert len(page.get("content", "")) <= 600
            for row in page.get("content", "").split("\n"):
                if not row:
                    continue
                num, _, b = row.partition("|")
                collected.setdefault(int(num), []).append(b)
            if not page.get("truncated"):
                break
            offset, char_off = page["next_offset"], page.get("next_char_offset", 0)
    assert {n: "".join(collected[n]) for n in sorted(collected)} == \
        {i + 1: ln for i, ln in enumerate(lines)}


def test_e2e_long_line_continuation_no_loss_no_block(monkeypatch, tmp_path):
    _bind_local(monkeypatch, tmp_path)
    rrc.register_route_read_cap("t5e2c6b-longline", 400)
    long_line = "MARK" + "Z" * 1496 + "END"  # 1500 chars: under the backend per-line clamp
    target = tmp_path / "long.txt"
    target.write_text(long_line + "\nafter-one\nafter-two\n", encoding="utf-8")

    with rrc.read_route("t5e2c6b-longline"):
        collected: dict[int, list[str]] = {}
        offset, char_off, steps = 1, 0, 0
        while steps < 60:
            steps += 1
            page = _j(read_file_tool(str(target), offset=offset, limit=2000,
                                     char_offset=char_off, task_id="t5e-long"))
            # No BLOCKED: each continuation page is a distinct region for the
            # loop guard, so a long line can never trip the repeat-read block.
            assert not page.get("error"), page
            content = page.get("content", "")
            assert len(content) <= 400
            for row in content.split("\n"):
                if not row:
                    continue
                num, _, b = row.partition("|")
                collected.setdefault(int(num), []).append(b)
            if not page.get("truncated"):
                break
            nxt_off, nxt_co = page["next_offset"], page.get("next_char_offset", 0)
            assert (nxt_off, nxt_co) > (offset, char_off)
            offset, char_off = nxt_off, nxt_co
        else:
            pytest.fail("long-line pagination did not terminate")
    assert steps >= 4  # 1500 chars at <=~398/page takes several pages
    assert "".join(collected[1]) == long_line  # the legacy caveat is gone: no silent loss
    assert "".join(collected[2]) == "after-one"
    assert "".join(collected[3]) == "after-two"


def test_e2e_route_mode_dedup_and_repeat_protection(monkeypatch, tmp_path):
    _bind_local(monkeypatch, tmp_path)
    rrc.register_route_read_cap("t5e2c6b-dedup", 300)
    target = tmp_path / "d.txt"
    target.write_text("W" * 900 + "\n", encoding="utf-8")

    with rrc.read_route("t5e2c6b-dedup"):
        pages = []
        offset, char_off = 1, 0
        for _ in range(20):
            page = _j(read_file_tool(str(target), offset=offset, limit=2000,
                                     char_offset=char_off, task_id="t5e-dd"))
            assert not page.get("error"), page
            pages.append(page)
            if not page.get("truncated"):
                break
            offset, char_off = page["next_offset"], page.get("next_char_offset", 0)
        assert len(pages) >= 3  # 900 chars at <=~298/page
        # Every continuation page served real content, never a dedup stub.
        assert all(p.get("content") for p in pages)
        # Re-reading the first page (same region, unchanged file) still dedups.
        again = _j(read_file_tool(str(target), offset=1, limit=2000,
                                  char_offset=0, task_id="t5e-dd"))
        assert again.get("dedup") is True or again.get("status") == "unchanged"


def test_e2e_handler_wiring(monkeypatch, tmp_path):
    """The registry handler passes char_offset through and the cap applies."""
    _bind_local(monkeypatch, tmp_path)
    rrc.register_route_read_cap("t5e2c6b-wire", 300)
    target = tmp_path / "w.txt"
    target.write_text("".join(f"row-{i}\n" for i in range(50)), encoding="utf-8")
    with rrc.read_route("t5e2c6b-wire"):
        via_handler = _j(file_tools._handle_read_file({"path": str(target)}, task_id="t5e-h"))
    assert not via_handler.get("error"), via_handler
    assert via_handler.get("route_capped") is True
    assert len(via_handler["content"]) <= 300


# ---------------------------------------------------------------------------
# End-to-end: non-target routes are unchanged
# ---------------------------------------------------------------------------

def test_e2e_non_target_routes_unchanged(monkeypatch, tmp_path):
    _bind_local(monkeypatch, tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir(exist_ok=True)
    (home / "config.yaml").write_text(json.dumps({"file_read_max_chars": 60}), encoding="utf-8")
    target = tmp_path / "b.txt"
    target.write_text("".join(f"line-{i:03d} payload\n" for i in range(1, 20)), encoding="utf-8")

    # (a) No route selected: the legacy profile-wide budget, legacy field shape.
    legacy = _j(read_file_tool(str(target), task_id="t5e-legacy"))
    assert legacy.get("truncated") is True and legacy.get("truncated_by") == "bytes"
    assert legacy.get("next_offset", 0) > 1
    for key in ("route_capped", "read_route", "next_char_offset", "wrapped_line"):
        assert key not in legacy, key

    # The legacy long-line caveat is preserved for non-target routes (we did
    # not change other routes' behaviour, caveat included).
    one_long = tmp_path / "ol.txt"
    one_long.write_text("Z" * 120 + "\n", encoding="utf-8")
    long_legacy = _j(read_file_tool(str(one_long), task_id="t5e-legacy2"))
    assert long_legacy.get("truncated") is True and long_legacy.get("truncated_lines") is True
    assert "route_capped" not in long_legacy

    # (b) char_offset is ignored without a selected route: byte-identical output.
    a = read_file_tool(str(target), task_id="t5e-co-a")
    b = read_file_tool(str(target), task_id="t5e-co-b", char_offset=999999)
    assert a == b

    # (c) A selected-but-unregistered route is inert: legacy behaviour.
    with rrc.read_route("t5e2c6b-unregistered"):
        inert = _j(read_file_tool(str(target), task_id="t5e-inert"))
    assert inert.get("truncated_by") == "bytes" and "route_capped" not in inert

    # (d) A different registered route gets its own cap.
    rrc.register_route_read_cap("t5e2c6b-alt", 300)
    with rrc.read_route("t5e2c6b-alt"):
        alt = _j(read_file_tool(str(target), task_id="t5e-alt"))
    assert alt.get("route_capped") is True and len(alt["content"]) <= 300
    assert alt.get("read_route") == "t5e2c6b-alt"

    # (e) With no config and no route, the default budget is untouched.
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home2"))
    small = tmp_path / "s.txt"
    small.write_text("tiny\n", encoding="utf-8")
    plain = _j(read_file_tool(str(small), task_id="t5e-plain"))
    assert not plain.get("truncated") and "route_capped" not in plain


def test_e2e_directory_listing_route_cap_does_not_break(monkeypatch, tmp_path):
    _bind_local(monkeypatch, tmp_path)
    rrc.register_route_read_cap("t5e2c6b-dirs", 200)
    d = tmp_path / "dirlist"
    d.mkdir()
    for i in range(30):
        (d / f"entry-{i:02d}.txt").write_text("x\n", encoding="utf-8")
    with rrc.read_route("t5e2c6b-dirs"):
        listing = _j(read_file_tool(str(d), task_id="t5e-dl"))
    assert not listing.get("error"), listing
    base = _j(read_file_tool(str(d), task_id="t5e-dl-base"))
    assert not base.get("error"), base


def test_e2e_extracted_document_route_cap(monkeypatch, tmp_path):
    _bind_local(monkeypatch, tmp_path)
    rrc.register_route_read_cap("t5e2c6b-doc", 400)
    marker_line = "MARKER" + "x" * 1400 + "ENDMARKER"  # under the 2000-char line clamp
    nb = {"nbformat": 4, "nbformat_minor": 4, "metadata": {}, "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": [marker_line]},
        {"cell_type": "markdown", "metadata": {}, "source": ["short note"]},
    ]}
    nbp = tmp_path / "nb.ipynb"
    nbp.write_text(json.dumps(nb), encoding="utf-8")

    with rrc.read_route("t5e2c6b-doc"):
        collected: dict[int, list[str]] = {}
        offset, char_off, steps = 1, 0, 0
        while steps < 40:
            steps += 1
            page = _j(read_file_tool(str(nbp), offset=offset, limit=2000,
                                     char_offset=char_off, task_id="t5e-doc"))
            assert not page.get("error"), page
            content = page.get("content", "")
            assert len(content) <= 400
            for row in content.split("\n"):
                if not row:
                    continue
                num, _, b = row.partition("|")
                collected.setdefault(int(num), []).append(b)
            if not page.get("truncated"):
                break
            offset, char_off = page["next_offset"], page.get("next_char_offset", 0)
        else:
            pytest.fail("extracted-document pagination did not terminate")
    whole = "".join("".join(collected[n]) for n in sorted(collected))
    assert "MARKER" in whole and "ENDMARKER" in whole


@pytest.mark.parametrize("name", ["plain.txt", "book.ipynb"])
def test_e2e_cell_read_ignores_the_route_cap(monkeypatch, tmp_path, name):
    """A cell's read is consumed by code, so neither the plain nor the extracted path pages it;
    the same read by the model on the same route is capped."""
    _bind_local(monkeypatch, tmp_path)
    rrc.register_route_read_cap("t5e2c6b-cell", 300)
    body = "\n".join(f"row-{i:03d} payload" for i in range(60))
    if name.endswith(".ipynb"):
        body = json.dumps({"nbformat": 4, "nbformat_minor": 4, "metadata": {}, "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": [body]}]})
    target = tmp_path / name
    target.write_text(body, encoding="utf-8")
    with rrc.read_route("t5e2c6b-cell"):
        with tracking.programmatic_file_read():
            cell = _j(read_file_tool(str(target), task_id="t5e-cell"))
        model = _j(read_file_tool(str(target), task_id="t5e-cell-model"))
    assert "row-000" in cell["text"] and "row-059" in cell["text"]
    assert "route_capped" not in cell and not cell.get("truncated")
    assert model.get("route_capped") is True and len(model["content"]) <= 300
