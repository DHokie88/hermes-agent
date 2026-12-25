"""What a real dispatched worker is told about refused commands, and that following it works.

The worker's first request must name the refused kinds when its profile leaves approvals on, and must not
when approvals are off. The scripted worker then tries the refused way and the advised way, so the verdict
is the live gate's, through the real terminal and file tools.
"""

from __future__ import annotations

import json
import sys

import pytest

from tests.e2e.core.kanban._helpers import Board
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall

pytestmark = [
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc worker liveness"),
    pytest.mark.live_system_guard_bypass,  # teardown SIGKILLs this board's reparented workers
]

STEPS = (
    ToolCall("terminal", {"command": "python3 -c 'print(\"INLINE\" + \"_RAN\")'"}),
    ToolCall("write_file", {"path": "probe.py", "content": "print('FILE' + '_RAN')\n"}),
    ToolCall("terminal", {"command": "python3 probe.py"}),
    ToolCall("kanban_complete", {"summary": "probed"}),
)


@pytest.mark.parametrize("mode, refused", [("manual", True), ("off", False)])
def test_worker_hears_about_refusals_only_where_they_happen(tmp_path, mode, refused) -> None:
    def responder(rec: dict):
        done = sum(m.get("role") == "tool" for m in rec["body"]["messages"])
        return STEPS[done] if done < len(STEPS) else Text("done")

    with FakeLLMServer(responder) as srv:
        board = Board(tmp_path, srv.base_url, extra_config=f"approvals:\n  mode: '{mode}'\n")
        try:
            tid = board.create("refusal card")
            board.dispatch()
            board.wait_worker_exit(tid, int(board.task(tid)["worker_pid"]))
            assert board.task(tid)["status"] == "done", board.diag(tid)
            requests = srv.main_requests()
            system = json.dumps([m for m in requests[0]["messages"] if m["role"] in ("system", "developer")])
            assert "Kanban task execution protocol" in system
            assert ("nobody is there to approve them" in system) is refused
            results = [str(m["content"]) for m in requests[-1]["messages"] if m.get("role") == "tool"]
            assert ("BLOCKED" in results[0]) is refused and ("INLINE_RAN" in results[0]) is not refused, results[0]
            assert "FILE_RAN" in results[2], results
        finally:
            board.kill_workers()
