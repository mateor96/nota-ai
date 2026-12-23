"""index.html and app.js have to agree with each other.

The frontend has no build step, so nothing checks that an element id the
script looks up exists in the page, or that a function named in an inline
handler is defined. A mismatch only shows in the browser - usually as a
TypeError that stops the script half-way through start-up. These checks run
in the normal suite; the behaviour itself is tested in tests/e2e.
"""
from __future__ import annotations

import re
from pathlib import Path

STATIC = Path(__file__).resolve().parent.parent / "app" / "static"
HTML = (STATIC / "index.html").read_text(encoding="utf-8")
JS = (STATIC / "app.js").read_text(encoding="utf-8")


def _ids_defined() -> set[str]:
    in_page = set(re.findall(r'\bid="([\w-]+)"', HTML))
    # Elements the script builds itself: id="..." inside template strings,
    # and `.id = '...'` on created elements.
    in_script = set(re.findall(r'\bid="([\w-]+)"', JS)) | set(re.findall(r"\.id\s*=\s*'([\w-]+)'", JS))
    return in_page | in_script


def test_every_element_the_script_looks_up_exists():
    looked_up = set(re.findall(r"getElementById\('([\w-]+)'\)", JS))
    assert looked_up, "no getElementById calls found - has the pattern changed?"
    assert looked_up - _ids_defined() == set()


def test_every_inline_handler_names_a_function_the_script_defines():
    handlers = re.findall(r'\bon(?:click|change|input)="([^"]+)"', HTML + JS)
    called = {name for h in handlers for name in re.findall(r"\b([A-Za-z_]\w*)\(", h)}
    called -= {"if"}
    defined = set(re.findall(r"^\s*(?:async\s+)?function\s+(\w+)\s*\(", JS, flags=re.M))
    assert called, "no inline handlers found - has the pattern changed?"
    assert called - defined == set()


def test_page_has_the_containers_the_script_fills():
    # Built by app.js at run time; an empty container is all the page provides.
    for element_id in ("jobs-list", "notices", "recovery-box", "jobs-badge"):
        assert f'id="{element_id}"' in HTML


def test_no_global_live_job_state_is_left():
    # The page once kept a global "current job" pair that delayed handlers
    # read when they ran; writes then went to whatever was current by then.
    # Writes are bound to an id captured at the time (see tests/e2e).
    assert "isLiveJob" not in JS
    assert "currentJobId" not in JS


def test_user_facing_messages_are_in_english():
    messages = re.findall(r"\b(?:alert|confirm)\('([^']+)'", JS)
    assert messages, "no alert or confirm calls found - has the pattern changed?"
    assert [m for m in messages if re.search(r"[äöüß]|\b(?:kein|nicht|auf|das)\b", m, re.I)] == []


def test_browsers_have_to_revalidate_the_page_files(client):
    for path in ("/", "/app.js", "/style.css"):
        first = client.get(path)
        assert first.headers["cache-control"] == "no-cache"
        again = client.get(path, headers={"If-None-Match": first.headers["etag"]})
        assert again.status_code == 304 and again.headers["cache-control"] == "no-cache"
