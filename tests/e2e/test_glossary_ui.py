"""The glossary in the browser: the manager (add, edit, delete terms and their
wrong forms), and replacing a known wrong form from the transcript view -
shown with its counts first, replaced only on the second click, undoable.

Every term here is invented: "Quorvex" is the term, "Korvex" what the
recogniser is supposed to have written instead.
"""
from __future__ import annotations

import copy

import pytest

pytest.importorskip("playwright.sync_api")

from .conftest import open_entry, shown_text, upload  # noqa: E402

A = "aaaaaaaa-0000-4000-8000-00000000000a"
B = "bbbbbbbb-0000-4000-8000-00000000000b"
C = "cccccccc-0000-4000-8000-00000000000c"


def _turn(speaker: str, start: float, *words: str) -> dict:
    timed = [{"word": " " + w, "start": round(start + 0.25 * i, 2), "end": round(start + 0.25 * i + 0.2, 2),
              "speaker": speaker} for i, w in enumerate(words)]
    return {"speaker": speaker, "start": timed[0]["start"], "end": timed[-1]["end"],
            "text": " ".join(words), "words": timed}


ALPHA = [
    _turn("SPEAKER_00", 0.1, "Der", "Korvex", "ist", "neu."),
    _turn("SPEAKER_01", 1.3, "Ja,", "der", "korvex,", "genau."),
]
BETA = [_turn("SPEAKER_00", 0.1, "Ohne", "Korvex", "geht", "nichts.")]
GAMMA = [_turn("SPEAKER_00", 0.1, "Hier", "steht", "nichts", "davon.")]


@pytest.fixture
def archive(server):
    """Three transcripts; two contain the wrong form, and the glossary knows it."""
    server.seed(A, "alpha.wav", segments=copy.deepcopy(ALPHA))
    server.seed(B, "beta.wav", segments=copy.deepcopy(BETA))
    server.seed(C, "gamma.wav", segments=copy.deepcopy(GAMMA))
    server.add_term("Quorvex", ["Korvex"])
    return server


def _open_glossary(page) -> None:
    page.click("#glossary-btn")
    page.wait_for_selector("#glossary-overlay", state="visible")
    page.wait_for_function("document.getElementById('glossary-status').textContent !== ''")


def _texts(server, entry_id: str) -> list[str]:
    return [s["text"] for s in server.entry(entry_id)["segments"]]


def _notice(page, text: str):
    return page.locator(f"#notices .notice:has-text('{text}')")


# ── Manager ──────────────────────────────────────────────────────────────────

class TestManager:
    def test_add_a_term_with_wrong_forms(self, page, server):
        _open_glossary(page)
        assert "No terms yet" in page.inner_text("#glossary-status")

        page.fill("#glossary-new-term", "  Quorvex ")
        page.fill("#glossary-new-forms", "Korvex, Chorwex ,")
        page.click("#glossary-add-btn")
        page.wait_for_selector("#glossary-list .glossary-entry")

        assert [(e["term"], e["wrong_forms"]) for e in server.glossary()] == [("Quorvex", ["Korvex", "Chorwex"])]
        assert page.input_value("#glossary-list .g-term") == "Quorvex"
        assert page.input_value("#glossary-list .g-forms") == "Korvex, Chorwex"
        assert page.input_value("#glossary-new-term") == ""          # ready for the next one
        assert "sent to the recogniser" in page.inner_text("#glossary-status")

    def test_enter_in_the_add_row_adds(self, page, server):
        _open_glossary(page)
        page.fill("#glossary-new-term", "Zephyrine")
        page.press("#glossary-new-term", "Enter")
        page.wait_for_selector("#glossary-list .glossary-entry")
        assert [e["term"] for e in server.glossary()] == ["Zephyrine"]

    def test_edit_a_term_and_its_wrong_forms(self, page, server):
        gid = server.add_term("Quorvex", ["Korvex"])
        _open_glossary(page)
        row = page.locator(f".glossary-entry[data-id='{gid}']")
        row.locator(".g-term").fill("Quorvex AG")
        row.locator(".g-forms").fill("Korvex, Korvex AG")
        with page.expect_response(lambda r: r.request.method == "PUT"):
            row.locator(".g-save").click()
        page.wait_for_function("document.querySelector('.g-term').value === 'Quorvex AG'")
        assert server.glossary() == [{"id": gid, "term": "Quorvex AG", "wrong_forms": ["Korvex", "Korvex AG"]}]

    def test_delete_a_term(self, page, server):
        server.add_term("Quorvex", ["Korvex"])
        keep = server.add_term("Zephyrine")
        _open_glossary(page)
        page.click(".glossary-entry:has(.g-term) >> nth=0 >> .g-delete")
        page.wait_for_function("document.querySelectorAll('#glossary-list .glossary-entry').length === 1")
        assert page.dialogs and "Quorvex" in page.dialogs[0][1]      # asked first
        assert [e["id"] for e in server.glossary()] == [keep]

    def test_a_refused_entry_says_why_and_stores_nothing(self, page, server):
        server.add_term("Quorvex")
        _open_glossary(page)
        for term, forms, reason in (("", "", "empty"),
                                    ("quorvex", "", "already in the glossary"),
                                    ("Zephyrine", "Zephyrine", "the term itself")):
            page.fill("#glossary-new-term", term)
            page.fill("#glossary-new-forms", forms)
            page.click("#glossary-add-btn")
            page.wait_for_function("r => document.getElementById('glossary-error').textContent.includes(r)", arg=reason)
        assert [e["term"] for e in server.glossary()] == ["Quorvex"]

    def test_terms_beyond_the_prompt_budget_are_flagged(self, page, server):
        for i in range(40):
            server.add_term(f"Quorvex Zephyrine Almendro {i}")
        _open_glossary(page)
        flagged = page.locator(".glossary-entry.not-sent").count()
        assert 0 < flagged < 40
        assert f"{40 - flagged} of 40 terms fit" in page.inner_text("#glossary-status")
        assert "not sent" in page.inner_text(".glossary-entry.not-sent >> nth=0")
        # The flagged ones are the LAST ones.
        assert page.locator("#glossary-list .glossary-entry >> nth=0").get_attribute("class") == "glossary-entry"

    def test_text_is_shown_as_text(self, page, server):
        server.add_term("<img src=x onerror=window.__x=1>", ['"><b>fett</b>'])
        server.seed(A, "alpha.wav", segments=[_turn("SPEAKER_00", 0.1, "Ein", '"><b>fett</b>', "Wort.")])
        _open_glossary(page)
        page.wait_for_selector("#glossary-found .glossary-pair")
        assert page.input_value(".g-term") == "<img src=x onerror=window.__x=1>"
        assert page.locator("#glossary-overlay img, #glossary-overlay b").count() == 0
        assert page.evaluate("window.__x") is None

    def test_an_edit_not_saved_yet_survives_changes_to_other_rows(self, page, server):
        """Saving one row or adding a term rebuilds the list. Text typed into
        another row and not saved yet used to be gone after that."""
        first = server.add_term("Quorvex", ["Korvex"])
        second = server.add_term("Zephyrine")
        _open_glossary(page)
        row = page.locator(f".glossary-entry[data-id='{first}']")
        other = page.locator(f".glossary-entry[data-id='{second}']")
        row.locator(".g-forms").fill("Korvex, Chorwex")                # typed, not saved

        other.locator(".g-forms").fill(" Sefirin ")
        with page.expect_response(lambda r: r.request.method == "PUT"):
            other.locator(".g-save").click()
        page.fill("#glossary-new-term", "Almendro")
        page.click("#glossary-add-btn")
        page.wait_for_function("document.querySelectorAll('#glossary-list .glossary-entry').length === 3")

        assert row.locator(".g-forms").input_value() == "Korvex, Chorwex"
        assert other.locator(".g-forms").input_value() == "Sefirin"    # the saved row shows what was stored
        assert server.glossary()[0]["wrong_forms"] == ["Korvex"]       # and nothing was saved on the side
        with page.expect_response(lambda r: r.request.method == "PUT"):
            row.locator(".g-save").click()
        assert server.glossary()[0]["wrong_forms"] == ["Korvex", "Chorwex"]

    def test_a_reload_that_fails_keeps_the_rows_and_what_was_typed(self, page, server):
        server.add_term("Quorvex", ["Korvex"])
        _open_glossary(page)
        page.fill("#glossary-list .g-forms", "Korvex, Chorwex")
        # The list cannot be fetched any more; adding a term still triggers a reload.
        page.route("**/glossary", lambda route: route.abort() if route.request.method == "GET" else route.continue_())
        page.fill("#glossary-new-term", "Zephyrine")
        page.click("#glossary-add-btn")
        page.wait_for_function("document.getElementById('glossary-error').textContent.includes('could not be loaded')")
        assert page.input_value("#glossary-list .g-forms") == "Korvex, Chorwex"
        page.unroute("**/glossary")

    def test_reopening_the_manager_shows_what_is_stored(self, page, server):
        server.add_term("Quorvex", ["Korvex"])
        _open_glossary(page)
        page.fill("#glossary-list .g-term", "Something abandoned")
        page.keyboard.press("Escape")
        page.wait_for_selector("#glossary-overlay", state="hidden")
        _open_glossary(page)
        page.wait_for_selector("#glossary-list .g-term")
        assert page.input_value("#glossary-list .g-term") == "Quorvex"
        assert [e["term"] for e in server.glossary()] == ["Quorvex"]

    def test_the_header_fits_a_narrow_window(self, page, server):
        """With the Glossary button the header row is wider than a phone-sized
        window; it has to wrap instead of pushing the settings button out."""
        page.set_viewport_size({"width": 390, "height": 800})
        page.wait_for_timeout(100)
        assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
        for button in ("#glossary-btn", ".settings-btn"):
            box = page.locator(button).bounding_box()
            assert box["x"] >= 0 and box["x"] + box["width"] <= 390, button
        # A window of ordinary width keeps title and buttons on one row.
        page.set_viewport_size({"width": 1280, "height": 900})
        page.wait_for_timeout(100)
        title = page.locator("header h1").bounding_box()
        tabs = page.locator("header .tabs").bounding_box()
        assert tabs["y"] < title["y"] + title["height"]

    def test_escape_and_the_close_button_close_it(self, page, server):
        _open_glossary(page)
        page.keyboard.press("Escape")
        page.wait_for_selector("#glossary-overlay", state="hidden")
        _open_glossary(page)
        page.click("#glossary-close")
        page.wait_for_selector("#glossary-overlay", state="hidden")


# ── Replace from the transcript view ─────────────────────────────────────────

class TestReplaceInTranscript:
    def test_a_known_wrong_form_is_offered_with_both_counts_and_not_replaced(self, page, archive):
        open_entry(page, "alpha.wav")
        page.wait_for_selector("#glossary-hits .glossary-pair")

        assert page.inner_text(".pair-what") == "“Korvex” → Quorvex"
        assert page.inner_text(".pair-counts") == "2× here · 3× in 2 transcripts in the archive"
        # Offered, not done.
        assert "Korvex" in shown_text(page) and "Quorvex" not in shown_text(page)
        assert _texts(archive, A) == [s["text"] for s in ALPHA]
        assert not page.is_visible(".pair-detail")

    def test_review_shows_where_it_occurs_and_cancel_replaces_nothing(self, page, archive):
        open_entry(page, "alpha.wav")
        page.click(".pair-review")
        page.wait_for_selector(".pair-detail", state="visible")

        examples = page.locator(".pair-example").all_inner_texts()
        assert examples == ["Der Korvex ist neu.", "Ja, der korvex, genau."]
        assert page.locator(".pair-example mark").all_inner_texts() == ["Korvex", "korvex"]
        assert "alpha.wav (2)" in page.inner_text(".pair-where") and "beta.wav (1)" in page.inner_text(".pair-where")
        assert page.inner_text(".pair-replace-here") == "REPLACE 2 IN THIS TRANSCRIPT"
        assert page.inner_text(".pair-replace-all") == "REPLACE ALL 3 IN 2 TRANSCRIPTS"

        page.click(".pair-cancel")
        page.wait_for_selector(".pair-detail", state="hidden")
        assert _texts(archive, A) == [s["text"] for s in ALPHA]
        assert archive.entry(B)["segments"] == BETA

    def test_replace_in_this_transcript_then_undo(self, page, archive):
        open_entry(page, "alpha.wav")
        page.click(".pair-review")
        page.click(".pair-replace-here")

        page.wait_for_function("document.getElementById('transcript').textContent.includes('Quorvex')")
        assert "Korvex" not in shown_text(page) and "korvex" not in shown_text(page)
        assert _texts(archive, A) == ["Der Quorvex ist neu.", "Ja, der Quorvex, genau."]
        assert archive.entry(B)["segments"] == BETA                      # only this transcript
        _notice(page, "Replaced 2× “Korvex” with “Quorvex”.").wait_for()
        # Nothing left to offer here.
        page.wait_for_selector("#glossary-hits", state="hidden")

        # The replaced words are marked, keep their timing and say what they were.
        replaced = page.locator(".w.replaced")
        assert replaced.count() == 2
        assert replaced.nth(1).inner_text().strip() == "Quorvex,"
        assert "korvex," in replaced.nth(1).get_attribute("title")
        assert replaced.nth(1).get_attribute("data-start") == str(ALPHA[1]["words"][2]["start"])

        _notice(page, "Replaced 2×").locator(".notice-action").click()
        page.wait_for_function("!document.getElementById('transcript').textContent.includes('Quorvex')")
        assert archive.entry(A)["segments"] == ALPHA                     # word for word, timing for timing
        _notice(page, "Restored “Korvex” in 2 places.").wait_for()
        # …and it is on offer again.
        page.wait_for_selector("#glossary-hits .glossary-pair")
        assert page.locator(".w.replaced").count() == 0

    def test_replace_everywhere_from_the_transcript(self, page, archive):
        open_entry(page, "alpha.wav")
        page.click(".pair-review")
        page.click(".pair-replace-all")

        _notice(page, "Replaced 3× “Korvex” with “Quorvex” in 2 transcripts.").wait_for()
        assert _texts(archive, A) == ["Der Quorvex ist neu.", "Ja, der Quorvex, genau."]
        assert _texts(archive, B) == ["Ohne Quorvex geht nichts."]
        assert archive.entry(C)["segments"] == GAMMA
        page.wait_for_function("document.getElementById('transcript').textContent.includes('Quorvex')")

    def test_a_count_that_changed_since_it_was_shown_replaces_nothing(self, page, archive):
        open_entry(page, "alpha.wav")
        page.click(".pair-review")
        assert "ALL 3" in page.inner_text(".pair-replace-all")
        # A new transcript with the wrong form arrives after the numbers were shown.
        archive.seed("dddddddd-0000-4000-8000-00000000000d", "delta.wav",
                     segments=[_turn("SPEAKER_00", 0.1, "Noch", "ein", "Korvex.")])

        page.click(".pair-replace-all")

        page.wait_for_selector(".pair-note")
        assert "Nothing was replaced" in page.inner_text(".pair-note")
        assert archive.entry(A)["segments"] == ALPHA and archive.entry(B)["segments"] == BETA
        # The rows were reloaded with the current numbers.
        assert page.inner_text(".pair-counts") == "2× here · 4× in 3 transcripts in the archive"

    def test_a_term_edited_since_it_was_shown_replaces_nothing(self, page, archive):
        open_entry(page, "alpha.wav")
        page.click(".pair-review")
        assert page.inner_text(".pair-term") == "Quorvex"
        # The entry is edited in another tab after the pair was shown here.
        gid = archive.glossary()[0]["id"]
        status = page.evaluate(
            """id => fetch(`/glossary/${id}`, {method: 'PUT', headers: {'Content-Type': 'application/json'},
                     body: JSON.stringify({term: 'Quorvex Zwei', wrong_forms: ['Korvex']})}).then(r => r.status)""", gid)
        assert status == 200

        page.click(".pair-replace-here")

        page.wait_for_selector(".pair-note")
        assert "Nothing was replaced" in page.inner_text(".pair-note")
        assert archive.entry(A)["segments"] == ALPHA
        assert "Zwei" not in shown_text(page)
        # The row was reloaded and now says what a replacement would write.
        assert page.inner_text(".pair-term") == "Quorvex Zwei"

    def test_no_box_for_a_transcript_without_known_wrong_forms(self, page, archive):
        open_entry(page, "gamma.wav")
        page.wait_for_timeout(400)
        assert not page.is_visible("#glossary-hits")

    def test_the_box_follows_the_entry_on_screen(self, page, archive):
        open_entry(page, "alpha.wav")
        page.wait_for_selector("#glossary-hits .glossary-pair")
        open_entry(page, "gamma.wav")
        page.wait_for_selector("#glossary-hits", state="hidden")
        open_entry(page, "beta.wav")
        page.wait_for_selector("#glossary-hits .glossary-pair")
        assert page.inner_text(".pair-counts") == "1× here · 3× in 2 transcripts in the archive"

    def test_the_box_of_the_previous_entry_is_gone_before_the_new_one_is_known(self, page, archive):
        """Its buttons are bound to the entry it was built for: left on screen
        while the next entry's lookup is still under way, "Replace in this
        transcript" would change the transcript that is no longer shown."""
        open_entry(page, "alpha.wav")
        page.wait_for_selector("#glossary-hits .glossary-pair")
        held = []
        # The lookup for the next entry is caught and not answered in time.
        page.route(f"**/glossary/occurrences?entry_id={C}", lambda route: held.append(route))
        open_entry(page, "gamma.wav")
        page.wait_for_timeout(300)
        assert len(held) == 1
        assert not page.is_visible("#glossary-hits")
        held[0].abort()

    def test_replacing_keeps_speaker_names_and_the_rest_of_the_view(self, page, archive):
        open_entry(page, "alpha.wav")
        page.fill(".chip-input >> nth=0", "Mara")
        page.click(".pair-review")
        with page.expect_response(lambda r: r.url.endswith(f"/archive/{A}") and r.request.method == "GET"):
            page.click(".pair-replace-here")
        page.wait_for_function("document.getElementById('transcript').textContent.includes('Quorvex')")
        assert page.inner_text(".turn >> nth=0 >> .turn-speaker") == "MARA"
        assert page.input_value(".chip-input >> nth=0") == "Mara"
        assert page.inner_text("#result-title") == "alpha.wav"

    def test_a_new_term_in_the_manager_is_offered_when_the_manager_closes(self, page, archive):
        open_entry(page, "gamma.wav")
        _open_glossary(page)
        page.fill("#glossary-new-term", "Etwas")
        page.fill("#glossary-new-forms", "nichts")
        page.click("#glossary-add-btn")
        page.wait_for_function("document.querySelectorAll('#glossary-list .glossary-entry').length === 2")
        page.click("#glossary-close")
        page.wait_for_selector("#glossary-hits .glossary-pair")
        assert page.inner_text("#glossary-hits .pair-what") == "“nichts” → Etwas"


# ── Replace from the manager, and the list of replacements ───────────────────

class TestManagerReplace:
    def test_the_manager_lists_what_was_found_in_the_archive(self, page, archive):
        _open_glossary(page)
        page.wait_for_selector("#glossary-found .glossary-pair")
        assert page.inner_text("#glossary-found .pair-counts") == "3× in 2 transcripts"
        page.click("#glossary-found .pair-review")
        assert page.locator("#glossary-found .pair-replace-here").count() == 0
        assert page.inner_text("#glossary-found .pair-replace-all") == "REPLACE ALL 3 IN 2 TRANSCRIPTS"
        assert _texts(archive, B) == ["Ohne Korvex geht nichts."]

    def test_replace_everywhere_then_undo_from_the_list(self, page, archive):
        _open_glossary(page)
        page.click("#glossary-found .pair-review")
        page.click("#glossary-found .pair-replace-all")

        page.wait_for_selector("#glossary-replacements .glossary-replacement")
        assert page.inner_text(".glossary-replacement span") == "“Korvex” → Quorvex · 3× in 2 transcripts"
        assert page.locator("#glossary-found .glossary-pair").count() == 0
        assert _texts(archive, A) == ["Der Quorvex ist neu.", "Ja, der Quorvex, genau."]
        assert _texts(archive, B) == ["Ohne Quorvex geht nichts."]

        page.click(".replacement-undo")
        page.wait_for_selector("#glossary-found .glossary-pair")
        assert page.locator("#glossary-replacements .glossary-replacement").count() == 0
        assert archive.entry(A)["segments"] == ALPHA and archive.entry(B)["segments"] == BETA

    def test_the_list_of_replacements_survives_a_reload(self, page, archive):
        open_entry(page, "beta.wav")
        page.click(".pair-review")
        page.click(".pair-replace-here")
        _notice(page, "Replaced 1×").wait_for()

        page.reload()
        _open_glossary(page)
        page.wait_for_selector("#glossary-replacements .glossary-replacement")
        page.click(".replacement-undo")
        page.wait_for_function("document.querySelectorAll('#glossary-replacements .glossary-replacement').length === 0")
        assert archive.entry(B)["segments"] == BETA

    def test_a_replacement_made_in_the_manager_shows_in_the_open_transcript(self, page, archive):
        open_entry(page, "alpha.wav")
        _open_glossary(page)
        page.click("#glossary-found .pair-review")
        page.click("#glossary-found .pair-replace-all")
        page.wait_for_function("document.getElementById('transcript').textContent.includes('Quorvex')")
        page.click("#glossary-close")
        page.wait_for_selector("#glossary-hits", state="hidden")


# ── A new transcription ──────────────────────────────────────────────────────

class TestNewTranscription:
    def test_the_decode_gets_the_terms_and_the_result_only_offers_the_replacement(self, page, server, tone):
        server.add_term("Quorvex", ["korvex"])
        server.add_term("Zephyrine")
        # The synthetic transcript of an upload names the file: "Opening of korvex here."
        upload(page, tone("korvex.wav"))
        page.wait_for_function("document.getElementById('result-title')?.textContent === 'korvex.wav'")
        page.wait_for_selector("#glossary-hits .glossary-pair")

        assert server.decode_glossaries == [["Quorvex", "Zephyrine"]]     # terms only, in order
        assert page.inner_text(".pair-counts") == "2× here · 2× in 1 transcript in the archive"
        assert "korvex" in shown_text(page) and "Quorvex" not in shown_text(page)
        (entry,) = server.entries()
        assert _texts(server, entry["id"]) == ["Opening of korvex here.", "Reply inside korvex now."]

    def test_a_transcript_without_any_turns_says_so(self, page, server):
        """A recording without speech can come back empty - with a glossary
        the decoder's recital of it over noise is dropped. The page must not
        just show a blank space."""
        server.seed(A, "rauschen.wav", segments=[])
        open_entry(page, "rauschen.wav")
        assert page.locator("#transcript .turn").count() == 0
        assert "No speech was recognised" in shown_text(page)
        # ...and a transcript with turns does not carry the hint.
        server.seed(B, "beta.wav", segments=copy.deepcopy(BETA))
        open_entry(page, "beta.wav")
        assert "No speech was recognised" not in shown_text(page)
        assert page.locator("#transcript .turn").count() == 1

    def test_without_a_glossary_the_decode_is_called_without_one(self, page, server, tone):
        upload(page, tone("plain.wav"))
        page.wait_for_function("document.getElementById('result-title')?.textContent === 'plain.wav'")
        assert server.decode_glossaries == [None]
        assert not page.is_visible("#glossary-hits")
