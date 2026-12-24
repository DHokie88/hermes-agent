"""Production wiring for route-scoped read_file result caps (kanban t_3caed4d7).

The candidate (t_d5be2c6b, commit 15e78240) ships the registry, selection and
paginator, but no live route selects itself — wiring a worker route to select
one is the documented integration step. This module is that minimal policy:

* the pinned private standby lane — the Phase 3 vault worker route
  (``aorus-qwen-standby``; t_e9ee32f4 contract: private, non-Qwen4, CPU-only
  single slot, ~24-40 tok/s prompt processing, 900s per-attempt cap) — gets a
  6,000-character read_file result cap. One oversized read then costs ~2.5k
  context tokens per page instead of ~16.7k (the read that grew vault run
  1359 from an 18.4k floor to 37k+ and blew the 900s cap);
* every other route is untouched: no registration applies to it, the
  selection is cleared for it, and the legacy profile-wide
  ``file_read_max_chars`` budget answers byte for byte.

The policy is applied at the tool-execution boundary
(``Agent._execute_tool_calls`` in run_agent.py) so the route selection lives
in the context the tools actually run in, and it tracks the session's current
provider on every tool round (a mid-session provider change re-selects or
deselects immediately). Registration alone changes nothing; an unregistered
selection is inert — the candidate module's contract.
"""

from __future__ import annotations

from typing import Any

# route (provider id) -> read_file result cap in characters.
# 6,000 chars ≈ 2,557 AORUS tokens per page (measured in t_3caed4d7 attempt 1,
# partial-findings); the paginator floor is MIN_ROUTE_CAP_CHARS (64) chars.
ROUTE_READ_CAP_POLICY: dict[str, int] = {
    "aorus-qwen-standby": 6000,
}


def apply_route_read_cap_policy(provider_id: Any) -> None:
    """Register + select the capped read route for *provider_id*, or deselect.

    Called at the tool-execution boundary with the session's current provider.
    A provider in :data:`ROUTE_READ_CAP_POLICY` gets its cap registered
    (idempotent) and selected; any other provider deselects, so the legacy
    profile-wide budget answers every read. Callers wrap this in their own
    failure guard: a policy error must not break tool execution.

    Identity forms: the runtime presents one configured route under two
    stable identities — the bare config name and the keyed ``custom:<name>``
    form (``hermes_cli.providers``' stable-custom identity;
    ``agent_init._custom_provider_runtime_ids`` accepts both for the same
    configured name). The table is matched under either form so the cap
    fires whichever identity the session carries; registration and selection
    stay self-consistent on the exact pid the session reports.
    """
    from tools.builtin.files import route_read_caps

    pid = str(provider_id or "").strip()
    cap = ROUTE_READ_CAP_POLICY.get(pid)
    if cap is None and pid.startswith("custom:"):
        cap = ROUTE_READ_CAP_POLICY.get(pid[len("custom:"):].strip())
    if cap is not None:
        route_read_caps.register_route_read_cap(pid, cap)
        route_read_caps.select_read_route(pid)
    else:
        route_read_caps.select_read_route(None)
