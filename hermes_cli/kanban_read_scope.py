"""Which model routes may read other cards than their own: Codex, Anthropic and self-hosted endpoints."""
from __future__ import annotations

from typing import Optional
from urllib.parse import urlparse

_TRUSTED_PROVIDERS = frozenset({"openai-codex", "anthropic"})
# Loopback relay ports that front cloud services: loopback, but not local.
_CLOUD_RELAY_PORTS = frozenset(range(18083, 18087))


def route_reads_board(provider: str, base_url: str) -> bool:
    """True for openai-codex, anthropic and a self-hosted http endpoint. Everything else is False,
    also an unknown route and a marker URL such as ``agy://local`` that stands for a cloud service."""
    if not provider.strip():
        return False
    if provider.strip().lower() in _TRUSTED_PROVIDERS:
        return True
    try:
        parsed = urlparse(base_url)
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    from agent.model_metadata import is_local_endpoint
    return is_local_endpoint(base_url) and port not in _CLOUD_RELAY_PORTS


def launch_reads_board(provider: Optional[str], config: dict) -> bool:
    """:func:`route_reads_board` before the session exists, for the card's provider and for every
    fallback the profile declares: the spawn prompt goes to whichever of them answers."""
    from hermes_cli.fallback_config import get_fallback_chain
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider
    block = config.get("model")
    held = block if isinstance(block, dict) else {}
    held_provider = str(held.get("provider") or "")
    pinned = str(provider or held_provider)
    routes = [(pinned, str(held.get("base_url") or "") if pinned == held_provider else "")]
    routes += [(str(e.get("provider") or ""), str(e.get("base_url") or "")) for e in get_fallback_chain(config)]
    for name, url in routes:
        if not url and name.strip().lower() not in _TRUSTED_PROVIDERS:
            named = _get_named_custom_provider(name, config=config, resolve_credentials=False) or {}
            url = str(named.get("base_url") or "")
        if not route_reads_board(name, url):
            return False
    return True
