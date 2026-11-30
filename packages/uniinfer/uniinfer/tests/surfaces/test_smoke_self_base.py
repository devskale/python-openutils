"""Smoke-Surface-Selbstaufruf: Base-Auflösung aus dem ASGI-Scope.

Hinter TLS-terminierenden Proxys mischt request.base_url das weitergeleitete
scheme (https, X-Forwarded-Proto) mit der lokalen Socket-Adresse →
„https://127.0.0.1:8124" → TLS gegen den Klartext-Port → SSL
RECORD_LAYER_FAILURE in ~14 ms, modellunabhängig (Vorfall 2026-11-30:
/v1/system/smoke meldete hab@ und tu@qwen-3.8-27b tot, während der echte
Chat-Router antwortete). _self_base muss stattdessen den eigenen
Listening-Socket per plain http nutzen. Hermetisch, kein Netz.
"""
import pytest
from starlette.requests import Request

from uniinfer.proxy_routers.smoke import _self_base


def _request(server, scheme="https", host_header=b"uniinfer.skale.dev"):
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/system/smoke",
        "scheme": scheme,
        "server": server,
        "headers": [(b"host", host_header)],
        "query_string": b"",
    }
    return Request(scope)


def test_local_socket_wins_over_forwarded_scheme():
    """Der Vorfalls-Fall: scheme=https + server=127.0.0.1:8124."""
    req = _request(("127.0.0.1", 8124), scheme="https")
    assert _self_base(req) == "http://127.0.0.1:8124"


def test_wildcard_host_normalized():
    """Listening auf 0.0.0.0 → loopback statt Wildcard."""
    req = _request(("0.0.0.0", 8123), scheme="https")
    assert _self_base(req) == "http://127.0.0.1:8123"


def test_env_override(monkeypatch):
    monkeypatch.setenv("UNIINFER_SELF_BASE_URL", "http://self.example:9/")
    req = _request(("127.0.0.1", 8124))
    assert _self_base(req) == "http://self.example:9"
    monkeypatch.delenv("UNIINFER_SELF_BASE_URL")
    assert _self_base(req) == "http://127.0.0.1:8124"


def test_fallback_without_server():
    """Kein server im Scope → request.base_url (Host-Header) als Fallback."""
    req = _request(None, scheme="https")
    assert _self_base(req) == "https://uniinfer.skale.dev"
