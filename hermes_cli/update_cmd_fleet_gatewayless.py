"""Gateway-less host evidence for the update-restart obligation (``update_cmd_fleet`` sibling).

An inventory-less obligation (the pre-inventory writer, or a tail that died before recording one)
has no owed set, so the live gateway matrix is its whole evidence. On a host that runs no gateway
(the Desktop app alone, #118742) that matrix is empty forever and the obligation could never
settle. An empty probe cannot tell that host from one whose gateway the dying update stopped, so
these readers ask the live host directly. A historical receipt is never consulted: it can belong
to an older update and says nothing about what runs now.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict

logger = logging.getLogger("hermes_cli.update_cmd")


def runtime_outside_gateway_evidence(runtime: dict) -> bool:
    """A serve/dashboard row the gateway matrix neither covers nor needs to.

    Its supervisor owns the restart (Desktop backend, launchd/systemd unit, Windows service), or it
    is a manual serve whose restart ``defer_manual_serve`` has handed to its own durable reminder.
    Unclassified backends and failed transfers stay evidence against settlement (#115090, #111494).
    """
    from hermes_cli.update_cmd_fleet import _SUPERVISOR_OWNED_SERVE_BACKENDS
    from hermes_cli.update_serve_obligations import defer_manual_serve

    return runtime.get("kind") in ("serve", "dashboard") and (
        defer_manual_serve(runtime) or runtime.get("supervisor") in _SUPERVISOR_OWNED_SERVE_BACKENDS
    )


def host_owes_no_gateway_restart() -> bool:
    """True when no profile expects a gateway to be running and every live runtime is outside the matrix.

    A ``gateway_state.json`` that does not say ``stopped``/``startup_failed`` belongs to a gateway
    that went away without a clean stop, which is what an update that died mid-restart leaves
    behind; it keeps the obligation. Profiles that never ran a gateway have no record at all.
    """
    from gateway.status import read_runtime_status
    from hermes_cli.update_inventory import collect_runtime_inventory
    from hermes_cli.update_receipt import _NOT_EXPECTED_STATES, _profile_homes

    for _profile, home in _profile_homes():
        record = read_runtime_status(home / "gateway_state.json")
        if record is None:
            continue
        state = record.get("gateway_state") if isinstance(record, dict) else None
        if not (isinstance(state, str) and state in _NOT_EXPECTED_STATES):
            return False
    return all(runtime_outside_gateway_evidence(asdict(runtime)) for runtime in collect_runtime_inventory().runtimes)


def startup_owes_nothing_beyond(starting_profile: str, receipt: dict, pending_manual: list[dict] | None) -> bool:
    """Read-only, startup-only: the previous update owes nothing but the gateway starting now.

    ``hermes gateway run`` reaches the startup hint before it registers itself, so the fleet
    cannot yet show the very gateway that is owed. That gateway loads the checkout on disk,
    so its own profile cannot be serving pre-update modules: it is excused. Every other owed
    identity must be covered by a live row, and every live row must already be current at HEAD.
    The owed set is the armed marker's inventory, else the receipt's: a checkout moved past the
    last update without one (a local merge) leaves no marker, only a receipt naming the older SHA.
    Never clears the marker: the stored obligation stands for the next command.
    """
    from hermes_cli.update_cmd import _current_checkout_sha
    from hermes_cli.update_cmd_fleet import (
        _fleet_covered_gateways,
        _fleet_restart_obligation_armed,
        _marker_owed_gateways,
        _obligation_fields,
        _receipt_owed_gateways,
    )
    from hermes_cli.update_receipt import collect_fleet_versions, row_is_external

    target = _current_checkout_sha()
    if not target:
        return False
    try:
        if _fleet_restart_obligation_armed():
            fields = _obligation_fields()
            if fields is None or fields.get("expected_sha", "").strip() != target:
                return False
            owed = _marker_owed_gateways(json.loads(fields.get("inventory", "null")))
        else:
            owed = None if pending_manual is None else _receipt_owed_gateways(receipt, pending_manual)
        fleet = collect_fleet_versions()
    except Exception as exc:  # a probe failure keeps the warning, as before
        logger.debug("Startup fleet-restart probe failed; keeping warning: %s", exc, exc_info=True)
        return False
    if owed is None:
        return False
    live = [row for row in fleet if not row_is_external(row)]
    covered = _fleet_covered_gateways(live)
    if covered is None or not owed - {("gateway", starting_profile)} <= covered:
        return False
    return all(row.get("state") == "current" and str(row.get("code_sha")) == target for row in live)
