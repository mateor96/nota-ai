"""Host and Origin checks for a server that is meant to be reached on localhost.

Binding to 127.0.0.1 keeps other machines out, but not other web pages: any
site open in the owner's browser can send requests to http://localhost:8765.

* DNS rebinding: a hostile page re-points its own domain at 127.0.0.1 and
  then talks to this server "same-origin", reading the archive. The browser
  still sends the attacker's name in the Host header, so every request whose
  Host is not a loopback name is refused.
* Cross-site requests: a page on another origin can fire a POST / PATCH /
  DELETE at this server without being able to read the answer. Browsers put
  the sending page's origin in the Origin header of such requests, so a
  state-changing request whose Origin is not a loopback origin is refused.
  Requests without an Origin header (curl, scripts) pass.
"""
from __future__ import annotations

import json
import os
from urllib.parse import urlsplit

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

# Comma-separated extra host names or addresses, for deliberately serving the
# app to other devices, e.g. NOTA_ALLOWED_HOSTS=my-mac.local,192.168.1.20
ALLOWED_HOSTS_ENV = "NOTA_ALLOWED_HOSTS"

_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def _normalize(host: str) -> str:
    # "LOCALHOST" and the fully-qualified "localhost." are the same name.
    return host.strip().lower().rstrip(".")


def allowed_hosts() -> frozenset[str]:
    # Read on every call: it is one dict lookup, and it means the variable is
    # honoured however and whenever the app object was created.
    extra = (_host_of(h) for h in os.environ.get(ALLOWED_HOSTS_ENV, "").split(","))
    return LOOPBACK_HOSTS | {h for h in extra if h}


def _host_of(netloc: str) -> str | None:
    """The host part of a Host header value ("name", "name:port", "[v6]:port")."""
    netloc = netloc.strip()
    if netloc.startswith("["):
        end = netloc.find("]")
        host, rest = netloc[1:end], netloc[end + 1:]
        if end == -1 or ":" not in host:   # brackets are for IPv6 literals only
            return None
    else:
        host, sep, port = netloc.partition(":")
        rest = sep + port
    port = rest[1:]
    if rest and not (rest[0] == ":" and (port == "" or (port.isascii() and port.isdigit()))):
        return None
    return _normalize(host) or None


def host_allowed(host_header: str | None) -> bool:
    if not host_header:
        return False
    return _host_of(host_header) in allowed_hosts()


def origin_allowed(origin_header: str) -> bool:
    # "null" (sandboxed frames, file:// pages) and anything unparseable have
    # no hostname and are refused.
    try:
        parts = urlsplit(origin_header.strip())
        host = parts.hostname
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not host:
        return False
    return _normalize(host) in allowed_hosts()


class LocalOnlyMiddleware:
    """Refuse requests that did not come from a page served by this app.

    A plain ASGI middleware rather than BaseHTTPMiddleware: it only looks at
    the request head, and it must not sit between the SSE endpoints and the
    client buffering or re-wrapping their streams.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        headers = scope.get("headers") or []
        hosts = [v.decode("latin-1") for k, v in headers if k.lower() == b"host"]
        # Exactly one Host: with two, which one a proxy or the browser meant
        # is anyone's guess, so neither is trusted.
        if len(hosts) != 1 or not host_allowed(hosts[0]):
            await self._reject(scope, send, "Host not allowed. Open the app via http://localhost.")
            return

        # A WebSocket handshake has no method; it is never a "safe" read.
        unsafe = scope["type"] == "websocket" or scope["method"].upper() not in _SAFE_METHODS
        if unsafe:
            origins = [v.decode("latin-1") for k, v in headers if k.lower() == b"origin"]
            if origins and not all(origin_allowed(o) for o in origins):
                await self._reject(scope, send, "Cross-site request refused.")
                return

        await self.app(scope, receive, send)

    @staticmethod
    async def _reject(scope, send, message: str) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = json.dumps({"error": message}).encode()
        await send({
            "type": "http.response.start",
            "status": 403,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        })
        await send({"type": "http.response.body", "body": body})
