"""The summary panel: structure, quotes that seek, and nothing a model wrote
ever becoming markup.

The server side runs for real, with a scripted model in place of a provider.
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("playwright.sync_api")

from app import main as main_module  # noqa: E402

from .conftest import open_entry  # noqa: E402

A = "aaaaaaaa-0000-0000-0000-000000000001"
EVIL = "<img src=x onerror=\"window.pwned=1\"><script>window.pwned=1</script>\"'>"


def item(**kw) -> dict:
    return {"label": "", "text": "Text", "due": "", "quote": "Reply inside alpha now.",
            "speaker": "SPEAKER_01", "start": 1.3, "verified": True, **kw}


def summary(*items, **kw) -> dict:
    return {"format": "nota-summary", "version": 1, "style": "meeting", "language": "de",
            "title": "Zusammenfassung", "overview": "SPEAKER_01 antwortet.", "incomplete": False, "parts": 1,
            "sections": [{"key": "points", "heading": "Wichtige Punkte", "items": list(items)}], **kw}


class Model:
    cut_off = False
    max_context = None

    def __init__(self, *tokens, error=None):
        self.tokens, self.error = tokens, error

    def provider_name(self):
        return "fake/model"

    async def context_window(self):
        return None

    async def stream_chat(self, prompt, schema=None):
        for token in self.tokens:
            yield token
        if self.error:
            raise self.error


@pytest.fixture
def shown(page, server, tone):
    """Open an entry that has the given stored summary."""
    def show(stored, audio=True):
        server.seed(A, "alpha.wav", audio=tone("alpha.wav") if audio else None)
        if stored:
            server.save_summary(A, stored)
        open_entry(page, "alpha.wav")
        return page.locator("#summary-content")
    return show


def html(page, markdown: str) -> str:
    return page.evaluate("s => markdownHtml(s)", markdown)


# ── Structured summaries ─────────────────────────────────────────────────────

def test_structure_is_rendered(shown):
    panel = shown(summary(
        item(label="Termin", text="Am Freitag.", due="Freitag"),
        item(text="Unbelegt.", quote="", speaker=None, start=None, verified=False), incomplete=True, parts=3))
    assert panel.locator("h4").all_inner_texts() == ["Wichtige Punkte"]
    assert panel.locator("ul > li").count() == 2
    first, second = panel.locator("li").all()
    assert first.locator("strong").inner_text() == "Termin:" and "(Freitag)" in first.inner_text()
    assert "“Reply inside alpha now.”" in first.inner_text()
    assert first.locator("button.summary-time").inner_text() == "00:01"
    assert "check this one" in second.inner_text() and "“" not in second.inner_text()
    assert second.locator("button").count() == 0
    assert "incomplete" in panel.inner_text() and "3 parts" in panel.inner_text()


def test_quote_time_plays_from_there(page, shown):
    shown(summary(item())).locator("button.summary-time").click()
    page.wait_for_function("document.getElementById('audio-player').currentTime >= 1.3")
    assert page.evaluate("document.getElementById('audio-player').currentTime") < 2.9


@pytest.mark.parametrize("file_is_gone", [False, True])
def test_quote_time_without_audio_goes_to_the_transcript(page, server, shown, file_is_gone):
    page.set_viewport_size({"width": 900, "height": 300})
    page.route("**/archive/*/audio", lambda route: route.fulfill(status=404))
    panel = shown(summary(*[item() for _ in range(12)]), audio=file_is_gone)
    if file_is_gone:
        page.wait_for_function("document.getElementById('audio-player').error")
    word = page.locator("#transcript .w", has_text="Reply")
    in_view = "e => { const r = e.getBoundingClientRect(); return r.top >= 0 && r.bottom <= innerHeight; }"
    page.evaluate("window.scrollTo(0, 0)")
    assert not word.evaluate(in_view)
    panel.locator("button.summary-time").first.click()
    page.wait_for_timeout(1200)
    assert word.evaluate(in_view)


def test_names_given_later_reach_the_summary(page, shown):
    panel = shown(summary(item(label="SPEAKER_00")))
    assert "Speaker 01 antwortet." in panel.inner_text()
    page.fill(".chip-input[data-id='SPEAKER_01']", "Bo & <b>Co</b>")
    assert "Bo & <b>Co</b> antwortet." in panel.inner_text()
    assert panel.locator(".summary-who").inner_text() == "Bo & <b>Co</b>"
    assert "Speaker 00:" in panel.inner_text()


# ── Escaping ─────────────────────────────────────────────────────────────────

def test_nothing_in_a_structured_summary_becomes_markup(page, shown):
    section = {"key": "points", "heading": EVIL, "items": [
        item(label=EVIL, text=EVIL, due=EVIL, quote=EVIL, speaker=EVIL)]}
    panel = shown(summary(overview=EVIL, sections=[section]))
    page.wait_for_timeout(300)
    assert panel.locator("img, script").count() == 0
    assert panel.inner_text().count("onerror") == 7
    assert page.evaluate("window.pwned") is None


@pytest.mark.parametrize("around", [
    "{}", "- {}", "# {}", "**{}**", "`{}`", "> {}", "```\n{}\n```", "1. {}\n   {}", "[x](javascript:{})"])
def test_nothing_in_a_text_summary_becomes_markup(page, shown, around):
    panel = shown(around.replace("{}", EVIL))
    page.wait_for_timeout(200)
    assert panel.locator("img, script, a").count() == 0
    assert "onerror" in panel.inner_text()
    assert page.evaluate("window.pwned") is None


# ── Text summaries ───────────────────────────────────────────────────────────

def test_summary_from_before_the_structure_still_shows(page, shown):
    panel = shown("- First point\n- Second point\n\nA closing line.")
    assert panel.locator("ul > li").all_inner_texts() == ["First point", "Second point"]
    assert panel.locator("p").inner_text() == "A closing line."
    assert "Regenerate" in page.text_content("#summarize-btn")


@pytest.mark.parametrize("markdown, expected", [
    ("# One\n## Two ##", "<h3>One</h3><h4>Two</h4>"),
    ("a\nb\n\nc", "<p>a<br>b</p><p>c</p>"),
    ("- a\n  - b\n- c", "<ul><li>a<ul><li>b</li></ul></li><li>c</li></ul>"),
    ("- a\n\n- b", "<ul><li>a</li><li>b</li></ul>"),
    ("3. a\n4. b", '<ol start="3"><li>a</li><li>b</li></ol>'),
    ("1. a\n- b", "<ol><li>a</li></ol><ul><li>b</li></ul>"),
    ("• a\n* b", "<ul><li>a</li><li>b</li></ul>"),
    ("> q\n> r", "<blockquote>q<br>r</blockquote>"),
    ("a\n---\nb", "<p>a</p><hr><p>b</p>"),
    ("```\n<x>\n```", "<pre>&lt;x&gt;</pre>"),
    ("**b** and *i* and _i_ and `c`",
     "<p><strong>b</strong> and <em>i</em> and <em>i</em> and <code>c</code></p>"),
    ("2 * 3 * 4 and snake_case_name", "<p>2 * 3 * 4 and snake_case_name</p>"),
    ("SPEAKER_00 and SPEAKER_01", "<p>Speaker 00 and Speaker 01</p>"),
])
def test_markdown(page, markdown, expected):
    assert html(page, markdown) == expected


# ── While and after generating ───────────────────────────────────────────────

def use(monkeypatch, model) -> None:
    monkeypatch.setattr(main_module, "get_summarizer", lambda cfg: model)


def test_generated_summary_is_shown_and_its_json_never_is(page, server, shown, monkeypatch):
    answer = json.dumps({"overview": "Two turns.", "points": [
        {"topic": "Reply", "text": "There is one.", "t": "[00:01]", "quote": "Reply inside alpha"}]})
    use(monkeypatch, Model(*[answer[i:i + 9] for i in range(0, len(answer), 9)]))
    panel = shown(None)
    page.evaluate("""() => {
      window.seen = [];
      const watch = id => new MutationObserver(() => window.seen.push(document.getElementById(id).textContent))
        .observe(document.getElementById(id), { childList: true, subtree: true, characterData: true });
      watch('summary-content'); watch('summary-stage-text');
    }""")
    page.click("#summarize-btn")
    panel.locator("li").wait_for()
    assert "“Reply inside alpha”" in panel.inner_text()
    seen = page.evaluate("window.seen")
    assert not any("overview" in s or "{" in s for s in seen)
    assert any("1 item so far" in s for s in seen)
    assert not page.is_visible("#summary-loading")
    assert server.entry(A)["summary"]["overview"] == "Two turns."


def test_failure_brings_the_stored_summary_back(page, shown, monkeypatch):
    from app.services.exceptions import ProviderModelError
    use(monkeypatch, Model(error=ProviderModelError("no such model")))
    panel = shown("- the old one")
    page.click("#summarize-btn")
    page.wait_for_selector("#summary-error", state="visible")
    assert "no such model" in page.inner_text("#summary-error")
    assert panel.locator("li").all_inner_texts() == ["the old one"]
    assert page.is_enabled("#summarize-btn")


# ── Exports from the page ────────────────────────────────────────────────────

def test_download_has_the_summary_with_names(page, shown):
    shown(summary(item(text="SPEAKER_01 sagt es.")))
    page.fill(".chip-input[data-id='SPEAKER_01']", "Bo")
    with page.expect_download() as download:
        page.click("button.dl-btn:has-text('Markdown')")
    text = open(download.value.path(), encoding="utf-8").read()
    assert text.startswith("## Zusammenfassung\n\nBo antwortet.")
    assert "- Bo sagt es.\n  > \"Reply inside alpha now.\" — Bo `00:01`" in text
    assert "## Transkript" in text and "SPEAKER_01" not in text


def test_pdf_has_the_summary(page, context, shown):
    shown(summary(item(), overview=EVIL))
    context.add_init_script("window.print = () => {}")
    with context.expect_page() as popup:
        page.click("button.dl-btn:has-text('PDF')")
    popup.value.wait_for_selector("h1")
    assert popup.value.locator("h1").all_inner_texts() == ["Zusammenfassung", "Transcript"]
    assert popup.value.locator(".summary li").count() == 1
    assert popup.value.locator(".summary button, .summary img").count() == 0


# ── Model picker ─────────────────────────────────────────────────────────────

def test_typing_a_key_asks_the_provider_for_its_models(page):
    asked = []

    def models(route):
        body = json.loads(route.request.post_data)
        asked.append(body.get("api_key"))
        route.fulfill(json={"models": ["live-1", "m-2"], "default": "m-2"} if body.get("api_key") else
                      {"models": ["m-1", "m-2", "m-3"], "default": "m-2", "note": "Built-in list."})

    page.route("**/models", models)
    page.click(".settings-btn")
    page.click(".provider-tile:has-text('Anthropic')")
    page.wait_for_selector("#sf-key")
    page.wait_for_selector("#sf-model:not([disabled])")
    assert page.input_value("#sf-model") == "m-2"              # the suggested one, not the first
    assert page.inner_text("#sf-model-hint") == "Built-in list."

    page.fill("#sf-key", "sk-typed")
    page.press("#sf-key", "Tab")
    page.wait_for_selector("#sf-model:not([disabled]) option[value='live-1']", state="attached")
    assert asked[-1] == "sk-typed" and asked[0] is None
    assert page.input_value("#sf-model") == "m-2"              # the choice survives the reload
    assert page.inner_text("#sf-model-hint") == ""


def test_saving_while_the_model_list_loads_keeps_the_chosen_model(page):
    """Clicking Save takes the focus out of the key field, and that reloads the
    list: the request goes out while the picker says "Loading…"."""
    page.evaluate("""() => {
      const original = window.fetch;
      window.fetch = (url, options) => {
        if (url !== '/models') return original(url, options);
        if (JSON.parse(options.body).api_key) return new Promise(() => {});      // never answers
        return Promise.resolve(new Response(JSON.stringify({ models: ['m-1', 'm-2', 'm-3'], default: 'm-2' })));
      };
    }""")
    page.click(".settings-btn")
    page.click(".provider-tile:has-text('Anthropic')")
    page.wait_for_selector("#sf-model:not([disabled])")
    page.select_option("#sf-model", "m-3")
    page.fill("#sf-key", "sk-typed")
    with page.expect_response("**/settings") as response:
        page.click("#settings-save-btn")
    assert "Loading" in page.inner_text("#sf-model")
    sent = json.loads(response.value.request.post_data)
    assert sent["model"] == "m-3" and sent["api_key"] == "sk-typed"


def _save_custom_prompt(page):
    page.evaluate("""() => fetch('/settings', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                body: JSON.stringify({ provider: 'openai', model: 'm-1',
                                                       prompt_style: 'custom', custom_prompt: 'Mine {transcript}' }) })""")


def test_saving_before_the_first_model_list_arrives_keeps_the_custom_prompt(page):
    _save_custom_prompt(page)
    page.evaluate("""() => {
      const original = window.fetch;
      window.fetch = (url, options) => url === '/models' ? new Promise(() => {}) : original(url, options);
    }""")
    page.click(".settings-btn")
    page.wait_for_selector("#sf-model", state="attached")
    with page.expect_response("**/settings") as response:
        page.click("#settings-save-btn")
    sent = json.loads(response.value.request.post_data)
    assert (sent["prompt_style"], sent["custom_prompt"]) == ("custom", "Mine {transcript}")
    assert (sent["provider"], sent["model"]) == ("openai", "m-1")


def test_nothing_can_be_saved_before_the_saved_settings_are_shown(page):
    page.evaluate("""() => {
      const original = window.fetch;
      window.fetch = (url, options) => url !== '/settings' || options ? original(url, options)
        : new Promise(resolve => { window.answerSettings = () => resolve(original(url)); });
    }""")
    page.click(".settings-btn")
    page.wait_for_function("!!window.answerSettings")
    assert page.is_disabled("#settings-save-btn") and page.is_disabled("#test-btn")
    page.evaluate("answerSettings()")
    page.wait_for_selector("#sf-prompt-style")
    assert page.is_enabled("#settings-save-btn") and page.is_enabled("#test-btn")


def test_saving_without_a_model_list_keeps_the_saved_model(page):
    """LM Studio is not running; the user only changes the summary style."""
    page.evaluate("""() => fetch('/settings', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                body: JSON.stringify({ provider: 'lmstudio', model: 'some/model' }) })""")
    page.route("**/models", lambda route: route.fulfill(json={"models": [], "error": "Cannot reach LM Studio"}))
    page.click(".settings-btn")
    page.wait_for_function("document.getElementById('sf-model-hint')?.textContent.includes('Cannot reach')")
    page.select_option("#sf-prompt-style", "interview")
    with page.expect_response("**/settings") as response:
        page.click("#settings-save-btn")
    assert json.loads(response.value.request.post_data)["model"] == "some/model"
