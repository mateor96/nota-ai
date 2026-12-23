"""Tests for app.security — Host and Origin checks on the localhost server.

Threats covered: DNS rebinding (a foreign name in the Host header) and
cross-site state-changing requests (a foreign Origin on POST/PATCH/DELETE).
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import db as db_module
from app import main as main_module
from app.security import ALLOWED_HOSTS_ENV, host_allowed, origin_allowed

from .conftest import SAMPLE_SEGMENTS


@pytest.fixture(autouse=True)
def _no_extra_hosts(monkeypatch):
    """The owner's shell may export the variable; tests start from the default."""
    monkeypatch.delenv(ALLOWED_HOSTS_ENV, raising=False)


# ── Pure checks ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("host", [
    "localhost", "localhost:8765", "LOCALHOST:8765", "localhost.", "localhost.:8765",
    "127.0.0.1", "127.0.0.1:8765", "127.0.0.1:1",
    "[::1]", "[::1]:8765",
])
def test_loopback_hosts_allowed(host):
    assert host_allowed(host)


@pytest.mark.parametrize("host", [
    None, "", "   ",
    "evil.example", "evil.example:8765",
    "localhost.evil.example", "127.0.0.1.evil.example", "evil-localhost", "notlocalhost",
    "localhost@evil.example", "localhost:8765@evil.example", "evil.example#localhost",
    "localhost evil.example", "localhost,evil.example", "localhost:abc", "localhost:8765:1",
    "192.168.1.20:8765", "0.0.0.0:8765", "127.0.0.2", "::1", "[::1", "[::1]x", "[::2]:8765",
    "[localhost]:8765", "[127.0.0.1]", "localhost:\u00b2", "localhost:-1", "localhost:87 65",
    "testserver",
])
def test_other_hosts_rejected(host):
    assert not host_allowed(host)


@pytest.mark.parametrize("origin", [
    "http://localhost:8765", "http://localhost", "https://localhost:8765", "HTTP://LOCALHOST:8765",
    "http://127.0.0.1:8765", "http://[::1]:8765", "http://localhost:3000",
])
def test_loopback_origins_allowed(origin):
    assert origin_allowed(origin)


@pytest.mark.parametrize("origin", [
    "", "null", "localhost:8765", "//localhost:8765", "file:///Users/x/page.html",
    "https://evil.example", "http://evil.example:8765",
    "http://localhost.evil.example", "http://localhost@evil.example", "http://localhost:8765@evil.example",
    "http://evil.example/?localhost", "http://evil.example#localhost",
    "chrome-extension://abcdefgh", "ftp://localhost", "http://[::1", "http://192.168.1.20:8765",
])
def test_other_origins_rejected(origin):
    assert not origin_allowed(origin)


def test_allowed_hosts_env_extends_both_checks(monkeypatch):
    monkeypatch.setenv(ALLOWED_HOSTS_ENV, " my-mac.local , 192.168.1.20:8765,, [fe80::1] ")
    assert host_allowed("my-mac.local:8765")
    assert host_allowed("MY-MAC.LOCAL")
    assert host_allowed("192.168.1.20:9000")
    assert host_allowed("[fe80::1]:8765")
    assert origin_allowed("http://my-mac.local:8765")
    assert origin_allowed("http://[fe80::1]:8765")
    assert host_allowed("localhost:8765")            # loopback stays allowed
    assert not host_allowed("evil.example")
    assert not host_allowed("my-mac.local.evil.example")
    assert not origin_allowed("http://evil.example")


# ── Through the app ──────────────────────────────────────────────────────────

@pytest.fixture
def at(storage):
    """Build a client that reaches the app under a given URL (→ Host header)."""
    clients = []

    def _at(base_url: str) -> TestClient:
        c = TestClient(main_module.app, base_url=base_url)
        c.__enter__()
        clients.append(c)
        return c

    yield _at
    for c in clients:
        c.__exit__(None, None, None)


@pytest.mark.parametrize("base_url", [
    "http://localhost:8765", "http://localhost", "http://127.0.0.1:8765", "http://127.0.0.1:50000",
])
def test_requests_to_loopback_names_are_served(at, base_url):
    c = at(base_url)
    assert c.get("/").status_code == 200
    assert c.get("/archive").json() == []
    assert c.post("/settings", json={"provider": "ollama"}).status_code == 200


@pytest.mark.parametrize("host", ["[::1]:8765", "[::1]", "LocalHost:8765", "localhost.:8765"])
def test_requests_with_other_loopback_host_spellings_are_served(client, host):
    # Sent as an explicit Host header: TestClient cannot be built on an IPv6 URL.
    assert client.get("/archive", headers={"Host": host}).json() == []
    assert client.post("/settings", json={"provider": "ollama"}, headers={"Host": host}).status_code == 200


def test_host_header_decides_not_the_url_the_client_thinks_it_uses(client):
    r = client.get("/archive", headers={"Host": "evil.example"})
    assert r.status_code == 403


@pytest.mark.parametrize("base_url", [
    "http://evil.example", "http://evil.example:8765", "http://localhost.evil.example:8765",
    "http://192.168.1.20:8765",
    "http://testserver",   # TestClient's default: production code knows no test-only host
])
async def test_foreign_host_is_refused_everywhere(at, base_url):
    """DNS rebinding: the attacker's page talks to us under its own name."""
    await db_module.init_db()
    await db_module.save_transcription("a", "private.mp3", SAMPLE_SEGMENTS)
    c = at(base_url)

    for path in ("/", "/app.js", "/archive", "/archive/a", "/archive/a/download/txt",
                 "/archive/search?q=hello", "/settings", "/jobs", "/progress/x", "/result/a/json"):
        r = c.get(path)
        assert r.status_code == 403, path
        assert "Hello there" not in r.text
        assert r.json() == {"error": "Host not allowed. Open the app via http://localhost."}
    assert c.post("/settings", json={"provider": "ollama"}).status_code == 403
    assert c.delete("/archive/a").status_code == 403
    assert c.post("/transcribe", files={"file": ("a.mp3", b"x", "audio/mpeg")}).status_code == 403

    assert await db_module.get_archive_entry("a") is not None
    assert (await db_module.get_settings())["provider"] == "lmstudio"
    assert main_module.jobs == {}


def test_missing_or_duplicate_host_header_is_refused(storage):
    """Driven at the ASGI level: an HTTP client library always sends one Host."""
    import anyio

    async def call(headers: list[tuple[bytes, bytes]]) -> int:
        sent = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            sent.append(message)

        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
            "method": "GET", "scheme": "http", "path": "/settings", "raw_path": b"/settings",
            "query_string": b"", "headers": headers,
            "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8765),
        }
        await main_module.app(scope, receive, send)
        return sent[0]["status"]

    async def run():
        await db_module.init_db()
        assert await call([(b"host", b"localhost:8765")]) == 200
        assert await call([]) == 403
        assert await call([(b"host", b"localhost:8765"), (b"host", b"evil.example")]) == 403
        assert await call([(b"host", b"evil.example"), (b"host", b"localhost:8765")]) == 403

    anyio.run(run)


@pytest.mark.parametrize("origin", [
    "https://evil.example", "http://localhost.evil.example:8765", "null", "http://192.168.1.20:8765",
])
async def test_cross_site_state_changes_are_refused(client, origin):
    await db_module.save_transcription("a", "f.mp3", SAMPLE_SEGMENTS)
    await db_module.save_settings("anthropic", "", "claude-sonnet-4-6", "sk-stored")
    headers = {"Origin": origin}

    responses = [
        client.post("/settings", json={"provider": "ollama", "clear_api_key": True}, headers=headers),
        client.post("/settings/test", json={"provider": "ollama"}, headers=headers),
        client.post("/models", json={"provider": "anthropic"}, headers=headers),
        client.post("/transcribe", files={"file": ("a.mp3", b"x", "audio/mpeg")}, headers=headers),
        client.patch("/archive/a/rename", json={"filename": "pwned"}, headers=headers),
        client.patch("/archive/a/names", json={"SPEAKER_00": "pwned"}, headers=headers),
        client.delete("/archive/a", headers=headers),
        client.put("/archive/a", headers=headers),
    ]
    for r in responses:
        assert r.status_code == 403, r.request.url
        assert r.json() == {"error": "Cross-site request refused."}

    # Nothing changed.
    entry = await db_module.get_archive_entry("a")
    assert entry["filename"] == "f.mp3" and entry["speaker_names"] == {}
    cfg = await db_module.get_settings()
    assert (cfg["provider"], cfg["api_key"]) == ("anthropic", "sk-stored")
    assert main_module.jobs == {}


@pytest.mark.parametrize("origin", [
    "http://localhost:8765", "http://127.0.0.1:8765", "http://[::1]:8765", None,
])
async def test_same_machine_and_originless_state_changes_pass(client, origin):
    """The app's own page sends a loopback Origin; curl and scripts send none."""
    await db_module.save_transcription("a", "f.mp3", SAMPLE_SEGMENTS)
    headers = {"Origin": origin} if origin else {}
    assert client.patch("/archive/a/rename", json={"filename": "renamed.mp3"}, headers=headers).status_code == 200
    assert client.post("/settings", json={"provider": "ollama"}, headers=headers).status_code == 200
    assert client.delete("/archive/a", headers=headers).status_code == 200


async def test_reads_are_not_subject_to_the_origin_check(client):
    """GET/HEAD/OPTIONS change nothing; a foreign page cannot read the answer
    anyway (no CORS headers are sent), and rebinding is stopped by the Host check."""
    await db_module.save_transcription("a", "f.mp3", SAMPLE_SEGMENTS)
    headers = {"Origin": "https://evil.example"}
    r = client.get("/archive/a", headers=headers)
    assert r.status_code == 200
    assert "access-control-allow-origin" not in r.headers
    assert client.head("/", headers=headers).status_code == 200


async def test_allowed_hosts_env_opens_the_app_for_that_name(at, monkeypatch):
    c = at("http://my-mac.local:8765")
    assert c.get("/archive").status_code == 403
    assert c.post("/settings", json={"provider": "ollama"},
                  headers={"Origin": "http://my-mac.local:8765"}).status_code == 403

    monkeypatch.setenv(ALLOWED_HOSTS_ENV, "my-mac.local")

    assert c.get("/archive").status_code == 200
    assert c.post("/settings", json={"provider": "ollama"},
                  headers={"Origin": "http://my-mac.local:8765"}).status_code == 200
    # Still no free pass for other origins or hosts.
    assert c.post("/settings", json={"provider": "lmstudio"},
                  headers={"Origin": "https://evil.example"}).status_code == 403
    assert at("http://evil.example").get("/archive").status_code == 403


def test_sse_stream_passes_through_the_middleware(client):
    """The check must not buffer or break the event streams behind it."""
    from app.jobs import Job

    job = Job("j1", "a.mp3")
    job.publish({"stage": "done", "pct": 100, "message": "Done!"})
    main_module.jobs["j1"] = job
    try:
        r = client.get("/progress/j1")
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        assert '"stage": "done"' in r.text
    finally:
        main_module.jobs.clear()
