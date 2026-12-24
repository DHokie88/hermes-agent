"""Route-scoped read_file result caps — isolated candidate (kanban t_d5be2c6b).

The profile-wide ``file_read_max_chars`` budget applies the same cap to every
route a session can run on. A worker pinned to a small private route — a lane
with a hard per-call context ceiling — needs a tighter cap on ``read_file``
results than the profile default, while every other route must keep today's
behaviour byte for byte.

This module is the candidate's self-contained half:

* an explicit route registry: a route gets a cap only when it is BOTH
  *registered* with a character ceiling and *selected* as the active route
  (:func:`select_read_route`, the :func:`read_route` context manager).
  Selection lives in a context variable, so concurrent sessions never observe
  each other's route;
* :func:`resolve_read_cap_chars` — the budget a read should use: the selected
  route's registered cap, else the caller's default (the legacy profile-wide
  value). With no route selected this is exactly the legacy value, so
  unselected routes are untouched;
* :func:`paginate_capped_page` — a pagination walk for line-numbered read
  content that fixes the long-first-line loss in the legacy truncator: a line
  longer than the cap is split across pages with a ``next_char_offset``
  resume, so every character is served exactly once, the cursor strictly
  advances on every page (no infinite loop), and cut positions avoid
  orphaning Unicode combining marks, ZWJ joiners, variation selectors,
  skin-tone modifiers and regional-indicator (flag) halves.

The tool integration (``tools/builtin/files/tool.py``) calls into this module
only while a capped route is active; the legacy ``_apply_char_budget`` path
still answers every other route unchanged. Wiring a live worker route to
select itself here is a separate integration step — this candidate ships no
configuration, service, or deployment change.
"""

from __future__ import annotations

import contextlib
import contextvars
import threading
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable, Optional

# Floor for a registered cap. The page must always carry at least one content
# character beyond the "N|" gutter, or pagination could not make progress on a
# line longer than the cap. 64 leaves >= ~50 content chars per mid-line page
# even for wide line numbers, and keeps a long line's page count sane.
MIN_ROUTE_CAP_CHARS = 64

_ROUTE_CAPS: dict[str, int] = {}
_ROUTE_CAPS_LOCK = threading.Lock()
_ACTIVE_ROUTE: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "route_read_cap_active", default=None)


# ---------------------------------------------------------------------------
# Registry and explicit route selection
# ---------------------------------------------------------------------------

def register_route_read_cap(route_id: str, max_chars: int) -> int:
    """Register *max_chars* as the read_file result cap for *route_id*.

    Registration alone changes nothing: the cap applies only while *route_id*
    is the selected active route. Returns the registered cap.
    """
    if not isinstance(route_id, str) or not route_id.strip():
        raise ValueError("route_id must be a non-empty string")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) \
            or max_chars < MIN_ROUTE_CAP_CHARS:
        raise ValueError(
            f"max_chars must be an int >= {MIN_ROUTE_CAP_CHARS} "
            f"(got {max_chars!r})")
    with _ROUTE_CAPS_LOCK:
        _ROUTE_CAPS[route_id.strip()] = max_chars
    return max_chars


def unregister_route_read_cap(route_id: str) -> bool:
    """Remove a registration; False when the route was not registered."""
    if not isinstance(route_id, str):
        return False
    with _ROUTE_CAPS_LOCK:
        return _ROUTE_CAPS.pop(route_id.strip(), None) is not None


def clear_route_read_caps() -> None:
    """Drop every registration (test/admin hygiene; selection is unaffected)."""
    with _ROUTE_CAPS_LOCK:
        _ROUTE_CAPS.clear()


def registered_route_read_caps() -> dict[str, int]:
    """A copy of the current route -> cap registrations."""
    with _ROUTE_CAPS_LOCK:
        return dict(_ROUTE_CAPS)


def route_read_cap_for(route_id: Optional[str]) -> Optional[int]:
    """The registered cap for *route_id*, or None."""
    if not isinstance(route_id, str):
        return None
    with _ROUTE_CAPS_LOCK:
        return _ROUTE_CAPS.get(route_id.strip())


def select_read_route(route_id: Optional[str]) -> None:
    """Make *route_id* the active read route (None deselects).

    A selection without a registered cap is inert: :func:`route_cap_active`
    stays False and reads keep the legacy budget.
    """
    _ACTIVE_ROUTE.set(route_id.strip() if isinstance(route_id, str) and route_id.strip() else None)


def active_read_route() -> Optional[str]:
    """The currently selected route id, or None."""
    return _ACTIVE_ROUTE.get()


@contextlib.contextmanager
def read_route(route_id: Optional[str]):
    """Scope a route selection to the block (tests, and any future runtime wiring)."""
    token = _ACTIVE_ROUTE.set(route_id.strip() if isinstance(route_id, str) and route_id.strip() else None)
    try:
        yield
    finally:
        _ACTIVE_ROUTE.reset(token)


def route_cap_active() -> bool:
    """True only when a route is selected AND has a registered cap."""
    return route_read_cap_for(_ACTIVE_ROUTE.get()) is not None


def resolve_read_cap_chars(default_getter: Callable[[], int]) -> int:
    """The read budget for the current context: the selected route's cap, else
    *default_getter()* (the legacy profile-wide value)."""
    cap = route_read_cap_for(_ACTIVE_ROUTE.get())
    if cap is not None:
        return cap
    return default_getter()


def coerce_char_offset(value: Any) -> int:
    """Best-effort non-negative int coercion for the mid-line resume position."""
    if isinstance(value, bool):
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


# ---------------------------------------------------------------------------
# Cluster-safe mid-line cuts
# ---------------------------------------------------------------------------

_ZWJ = "\u200d"
_KEYCAP = "\u20e3"
_RI_START, _RI_END = 0x1F1E6, 0x1F1FF
_VS_RANGES = ((0xFE00, 0xFE0F), (0xE0100, 0xE01EF))  # variation selectors
_SKIN_TONES = range(0x1F3FB, 0x1F3FF + 1)


def _is_regional_indicator(ch: str) -> bool:
    return bool(ch) and _RI_START <= ord(ch) <= _RI_END


def _cut_safe(body: str, k: int) -> bool:
    """True when cutting *body* at *k* (page ends before index *k*) keeps every
    cluster intact.

    Conservative edge rules, not full UAX #29 grapheme segmentation: losslessness
    never depends on this — it only keeps a page from opening or closing on an
    orphaned modifier, joiner, or flag half. A cut at *k* is unsafe when:

    * the next character is a combining mark (Mn/Me/Mc or a nonzero combining
      class), a variation selector, a skin-tone modifier, or the keycap — it
      must stay attached to the preceding character;
    * either side of the cut is a ZWJ — a joiner must not dangle at a page
      edge, so cuts fall to the edges of a ZWJ-joined run;
    * the cut falls inside a regional-indicator run at an odd offset — that
      would split a flag pair in half.
    """
    if k <= 0 or k >= len(body):
        return True
    prev, ch = body[k - 1], body[k]
    if prev == _ZWJ or ch == _ZWJ:
        return False
    cp = ord(ch)
    if unicodedata.combining(ch) or unicodedata.category(ch) in ("Mn", "Me", "Mc"):
        return False
    if cp == ord(_KEYCAP) or cp in _SKIN_TONES:
        return False
    if any(lo <= cp <= hi for lo, hi in _VS_RANGES):
        return False
    if _is_regional_indicator(prev) and _is_regional_indicator(ch):
        start = k - 1
        while start > 0 and _is_regional_indicator(body[start - 1]):
            start -= 1
        return (k - start) % 2 == 0
    return True


def _cluster_safe_cut(body: str, budget: int) -> int:
    """Largest cut position <= *budget* that keeps clusters intact, at least 1.

    The floor of 1 is the pagination progress guarantee: a pathological run
    (e.g. a long ZWJ chain) that admits no safe cut inside the budget still
    yields a one-character page, so the cursor advances and the walk terminates.
    """
    k = min(budget, len(body))
    while k > 1 and not _cut_safe(body, k):
        k -= 1
    return max(1, k)


# ---------------------------------------------------------------------------
# The capped pagination walk
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CappedPage:
    """One page of a capped read, plus the exact resume state for the next one.

    * ``content``: the page text, at most ``cap`` characters, line-numbered
      rows verbatim (``"N|body"`` joined by newlines).
    * ``truncated``: more input remains after this page.
    * ``next_offset`` / ``next_char_offset``: where the next read resumes —
      the line number, and the character position inside that line (nonzero
      only when the page ended mid-line).
    * ``wrapped_line``: the line split across pages, when this page ends
      mid-line (None at a line boundary).
    * ``lines_served``: rows on this page.
    * ``continued``: this page applied a mid-line resume to its first row.
    """

    content: str
    truncated: bool
    next_offset: int
    next_char_offset: int
    lines_served: int
    wrapped_line: Optional[int]
    continued: bool


def paginate_capped_page(content: str, offset: int, cap: int,
                         char_offset: int = 0) -> CappedPage:
    """Split line-numbered read content into a page of at most *cap* characters.

    *content* is the formatted page (``"N|body"`` rows joined by newlines) as
    the read path produced it. *offset* is the line number the read asked for;
    the first row's gutter should carry it. *char_offset* resumes mid-line:
    when a previous page ended inside the line at *offset*, the next read
    passes that line's number with the character position inside the line
    where the previous page stopped.

    Guarantees (each covered by tests/tools/builtin/files/test_route_read_caps.py):

    * every returned page is at most *cap* characters;
    * no character is lost: following ``next_offset``/``next_char_offset`` to
      exhaustion reconstructs the input exactly (gutters aside);
    * the cursor strictly advances on every page — a mid-line page always
      carries at least one content character and a line-boundary page always
      defers at least one whole line — so the walk cannot loop; rows whose
      gutter is below *offset* are never served (the window starts at it);
    * cut positions inside a line avoid orphaning Unicode clusters where the
      conservative :func:`_cut_safe` rules can (see above);
    * a resume applies to the first window row at *offset* and requires that
      row's gutter to match (the page moved on under it — file changed, tail
      window — and the resume is then ignored rather than applied to the wrong
      line); a resume past the end of its line marks that line fully served and
      advances to the next line.
    """
    if cap < MIN_ROUTE_CAP_CHARS:
        raise ValueError(
            f"route read cap must be >= {MIN_ROUTE_CAP_CHARS} chars (got {cap!r})")
    offset = max(1, int(offset))
    char_offset = max(0, int(char_offset))
    lines = content.split("\n") if content else []

    # Materialise (line_no, body, had_gutter) triples from the gutters.
    work: list[tuple[int, str, bool]] = []
    for idx, row in enumerate(lines):
        num_str, sep, body = row.partition("|")
        try:
            line_no = int(num_str) if sep else offset + idx
        except ValueError:
            line_no = offset + idx
        work.append((line_no, body, bool(sep)))
    # The requested window starts at *offset*: rows above it belong to earlier
    # reads and are never re-served here. Defensive totality — a caller passing
    # content that starts before *offset* still terminates, because a deferred
    # line always advances the cursor.
    work = [(line_no, body, gutter) for (line_no, body, gutter) in work if line_no >= offset]
    # Apply a mid-line resume to the first window row. It must carry the
    # requested offset's gutter: a resume that does not line up (the page moved
    # on under it — file changed, tail window) is ignored, not applied to the
    # wrong line.
    resume_base = 0  # absolute char base of the first row's body, when resumed
    if char_offset > 0 and work and work[0][0] == offset and work[0][2]:
        work[0] = (work[0][0], work[0][1][char_offset:], True)
        resume_base = char_offset
    if resume_base and work and not work[0][1]:
        # The resume landed past the end of its line: that line is fully served.
        work.pop(0)
        resume_base = 0
    if not work:
        # Empty input, or a resume that exhausted the only line.
        return CappedPage(content="", truncated=False,
                          next_offset=(offset + 1) if lines else offset,
                          next_char_offset=0, lines_served=0,
                          wrapped_line=None, continued=False)

    parts: list[str] = []
    used = 0
    truncated = False
    wrapped_line: Optional[int] = None
    next_offset = work[-1][0] + 1
    next_char_offset = 0
    for idx, (line_no, body, _gutter) in enumerate(work):
        gutter = f"{line_no}|"
        rendered = gutter + body
        addition = len(rendered) + (1 if parts else 0)
        if used + addition <= cap:
            parts.append(rendered)
            used += addition
            continue
        if parts:
            # Defer the whole line: it starts fresh on the next page.
            truncated = True
            next_offset, next_char_offset = line_no, 0
            break
        # The first row of this page alone exceeds the cap: split it mid-line.
        # The page is this row alone, so the whole cap is available to it.
        budget = max(1, cap - len(gutter))
        k = _cluster_safe_cut(body, budget)
        parts.append(gutter + body[:k])
        truncated = True
        wrapped_line = line_no
        next_offset = line_no
        next_char_offset = (resume_base if idx == 0 else 0) + k
        break
    return CappedPage(
        content="\n".join(parts),
        truncated=truncated,
        next_offset=next_offset,
        next_char_offset=next_char_offset,
        lines_served=len(parts),
        wrapped_line=wrapped_line,
        continued=bool(resume_base),
    )


def annotate_route_truncation(result_dict: dict, page: CappedPage, cap: int,
                              route_id: Optional[str] = None) -> None:
    """Annotate a read's result dict after :func:`paginate_capped_page` cut it.

    Sets the continuation fields (``next_offset`` plus ``next_char_offset``
    when the page ended inside a line) and a hint that names the exact resume
    call. ``truncated_by`` keeps the legacy ``"bytes"`` marker so the read
    tracker's end-line arithmetic is unchanged. Unlike the legacy truncator,
    nothing is lost: ``truncated_lines`` is never set, because the remainder
    of a wrapped line is retrievable via ``offset``/``char_offset``.
    """
    result_dict["truncated"] = True
    result_dict["truncated_by"] = "bytes"
    result_dict["route_capped"] = True
    result_dict["next_offset"] = page.next_offset
    result_dict["next_char_offset"] = page.next_char_offset
    if page.wrapped_line is not None:
        result_dict["wrapped_line"] = page.wrapped_line
    if route_id:
        result_dict["read_route"] = route_id
    hint = (f"Output capped at the {cap:,}-char read budget for the selected read route"
            f" after {page.lines_served} row(s). Use offset={page.next_offset}")
    if page.next_char_offset:
        hint += (f", char_offset={page.next_char_offset} to resume line "
                 f"{page.wrapped_line}: it is longer than the budget and "
                 f"continues across pages")
    else:
        hint += " to continue."
    result_dict["hint"] = hint
