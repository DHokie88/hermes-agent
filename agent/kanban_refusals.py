"""Tells an unattended Kanban worker what the approval gate refuses in its run, before its first try.

The gate itself is asked: every kind below is a harmless sample put to the same guard the tools call, so a
profile with approvals off, a kind on the command allowlist or a sandboxed terminal hears nothing about a
refusal it would never meet. Nothing here runs a sample or changes a decision.
"""

from __future__ import annotations

from collections.abc import Collection

from approval import gate
from approval.context import _is_single_query_approval_context

# What the worker reads -> a sample of it for the terminal guard.
_SCRIPTS = (("`python -c` / `node -e`", "python3 -c 'pass'"), ("heredoc scripts (`python3 - <<EOF`)", "python3 - <<'EOF'\npass\nEOF"))
_DELETES = (("`rm -r`", "rm -r probe"), ("`rm` on an absolute path", "rm /probe"))
_CODE_TOOLS = ("execute_code", "browser_exec")


def refusal_lines(tool_names: Collection[str]) -> str:
    """At most three lines for the worker's Kanban guidance; ``""`` where nothing is refused. Only a finite
    (``-q``) turn is asked about: there the gate always answers at once, so asking can never prompt a person."""
    if not _is_single_query_approval_context():
        return ""
    # health: allow PLC0415 -- the terminal tool is heavy and only a worker with refusals to check needs it
    from tools.terminal_tool import _docker_has_host_access, _get_env_config
    config = _get_env_config()
    env_type, host_access = config["env_type"], _docker_has_host_access(config)

    def refused(kinds: tuple[tuple[str, str], ...]) -> list[str]:
        return [label for label, sample in kinds
                if not gate.check_dangerous_command(sample, env_type, has_host_access=host_access)["approved"]]

    terminal = "terminal" in tool_names
    scripts = refused(_SCRIPTS) if terminal else []
    # browser_exec runs on this host whatever the terminal backend is.
    scripts += [f"`{tool}`" for tool in _CODE_TOOLS if tool in tool_names and not gate.check_execute_code_guard(
        "pass", "local" if tool == "browser_exec" else env_type, has_host_access=host_access, tool=tool)["approved"]]
    deletes = refused(_DELETES) if terminal else []
    lines = []
    if scripts or deletes:
        lines.append(f"- Do not try these, nobody is there to approve them and they are always refused: {', '.join(scripts + deletes)}.")
    if scripts and {"terminal", "write_file"} <= set(tool_names):
        lines.append("- Instead, save the script with `write_file` and run the file (`python3 probe.py`, `bash probe.sh`); "
                     "edit files with `patch`.")
    if deletes:
        lines.append("- Leave temporary folders alone and take a new name for the next one; do not delete from a script either.")
    return "".join(f"\n{line}" for line in lines)
