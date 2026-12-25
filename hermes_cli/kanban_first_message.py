"""The card text this worker process put in its first message, so ``kanban_show`` need not repeat it.

Only for the worker's own card, and only while that message is still in the conversation:
``conversation_compression._reset_read_dedup_caches`` forgets it at every boundary that may have
summarized it away, and the next ``kanban_show`` returns everything again.
"""
from __future__ import annotations

import re

from agent.delegation_context import owned_kanban_task

IN_FIRST_MESSAGE = "[whole in your first message, not repeated here]"
# An unchanged section only differs in the ages it was rendered with.
_AGE = re.compile(r"(\d\d:\d\d, |\(completed )(?:just now|\d+[mhd] ago)")

_sent: dict[str, tuple[str, str]] = {}  # task id -> (title and body, rendered worker context)


def note_first_message(task_id: str, title_and_body: str, context: str) -> None:
    _sent[task_id] = (title_and_body, _AGE.sub(r"\1", context).strip() + "\n\n")


def forget_first_messages() -> None:
    _sent.clear()


class FirstMessage:
    """What the first message of the worker that owns *task_id* holds; empty for every other caller."""

    def __init__(self, task_id: str) -> None:
        self._title_and_body, self._context = _sent.get(task_id if owned_kanban_task() == task_id else "", ("", ""))

    def __bool__(self) -> bool:
        return bool(self._context)

    def holds(self, rendered: str) -> bool:
        """True when *rendered*, a whole section or comment with its heading, is there uncut."""
        rendered = _AGE.sub(r"\1", rendered).strip()
        return bool(rendered) and rendered + "\n\n" in self._context

    def holds_body(self, title: str, body: str) -> bool:
        """Compared as a whole: an edit that only cut the end off would still be found in the old text."""
        return self._title_and_body == f"{title}\n\n{body}" and self.holds(f"## Body\n{body.strip()}")
