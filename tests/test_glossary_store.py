"""Tests for the glossary's storage (app.db) and its HTTP endpoints (app.main):
the schema migration, entry CRUD with validation, and confirm-then-replace
with undo on archived transcripts. Every term here is invented."""
from __future__ import annotations

import json
from pathlib import Path

import aiosqlite
import pytest

from app import db as db_module
from app import main as main_module
from app.db import (
    GlossaryConflict,
    ReplacementChanged,
    add_glossary_entry,
    apply_replacement,
    get_archive_entry,
    glossary_occurrences,
    init_db,
    list_glossary,
    list_replacements,
    save_transcription,
    search_archive,
    undo_replacement,
)
from app.jobs import Job


def _turn(speaker: str, start: float, *words: str) -> dict:
    timed = [{"word": w, "start": round(start + 0.5 * i, 2), "end": round(start + 0.5 * i + 0.4, 2),
              "speaker": speaker} for i, w in enumerate(words)]
    return {"speaker": speaker, "start": timed[0]["start"], "end": timed[-1]["end"],
            "text": "".join(words).strip(), "words": timed}


# Two transcripts that both contain the invented mis-hearing "Korvex".
ALPHA = [
    _turn("SPEAKER_00", 0.0, " Der", " Korvex", " ist", " neu."),
    _turn("SPEAKER_01", 3.0, " Ja,", " der", " korvex,", " genau."),
]
BETA = [
    _turn("SPEAKER_00", 0.0, " Ohne", " Korvex", " geht", " nichts."),
    _turn("SPEAKER_00", 4.0, " Etwas", " anderes."),
]
GAMMA = [_turn("SPEAKER_00", 0.0, " Hier", " steht", " nichts", " davon.")]


@pytest.fixture
async def archive(initialized_db):
    await save_transcription("alpha", "alpha.m4a", ALPHA)
    await save_transcription("beta", "beta.m4a", BETA)
    await save_transcription("gamma", "gamma.m4a", GAMMA)


async def _segments(entry_id: str) -> list:
    return (await get_archive_entry(entry_id))["segments"]


async def _search_ids(q: str) -> set[str]:
    return {row["id"] for row in await search_archive(q)}


# ── Migration ────────────────────────────────────────────────────────────────

async def _tables() -> set[str]:
    async with aiosqlite.connect(db_module.DB_PATH) as db:
        async with db.execute("SELECT name FROM sqlite_master WHERE type='table'") as cur:
            return {row[0] for row in await cur.fetchall()}


async def test_a_new_database_has_the_glossary_tables(storage: Path):
    await init_db()
    assert {"glossary", "glossary_replacements"} <= await _tables()


async def test_a_version_1_database_is_migrated_and_keeps_its_archive(storage: Path):
    """A database written before there was a glossary: schema version 1, no
    glossary tables, one archived transcript."""
    await init_db()
    await save_transcription("old", "old.m4a", ALPHA)
    async with aiosqlite.connect(db_module.DB_PATH) as db:
        await db.execute("DROP TABLE glossary")
        await db.execute("DROP TABLE glossary_replacements")
        await db.execute("UPDATE schema_version SET version = 1")
        await db.commit()
    assert "glossary" not in await _tables()

    await init_db()

    assert {"glossary", "glossary_replacements"} <= await _tables()
    async with aiosqlite.connect(db_module.DB_PATH) as db:
        async with db.execute("SELECT version FROM schema_version") as cur:
            assert (await cur.fetchone())[0] == db_module.SCHEMA_VERSION
    assert await _segments("old") == ALPHA
    assert await list_glossary() == []


async def test_the_migration_keeps_existing_glossary_rows(storage: Path):
    await init_db()
    await add_glossary_entry("Quorvex", ["Korvex"])
    await init_db()
    assert [e["term"] for e in await list_glossary()] == ["Quorvex"]


# ── Entries ──────────────────────────────────────────────────────────────────

async def test_entries_come_back_in_the_order_they_were_added(initialized_db):
    for term in ("Zephyrine", "Quorvex", "Almendro"):
        await add_glossary_entry(term, [])
    assert [e["term"] for e in await list_glossary()] == ["Zephyrine", "Quorvex", "Almendro"]


async def test_the_same_term_in_another_case_is_a_conflict(initialized_db):
    await add_glossary_entry("Ölquorvex", [])
    with pytest.raises(GlossaryConflict):
        await add_glossary_entry("ÖLQUORVEX", [])       # not ASCII-only
    assert len(await list_glossary()) == 1


async def test_the_glossary_has_a_size_limit(initialized_db, monkeypatch):
    monkeypatch.setattr(db_module.glossary_rules, "MAX_ENTRIES", 2)
    await add_glossary_entry("Zephyrine", [])
    await add_glossary_entry("Quorvex", [])
    with pytest.raises(db_module.glossary_rules.GlossaryError):
        await add_glossary_entry("Almendro", [])
    assert len(await list_glossary()) == 2


async def test_replacement_ids_are_never_reused(archive):
    """The id is written into the transcripts; a second replacement must not
    get the id of one that was undone."""
    first = await apply_replacement("Korvex", "Quorvex", entry_id="beta", expect=1)
    await undo_replacement(first["id"])
    second = await apply_replacement("Korvex", "Quorvex", entry_id="beta", expect=1)
    assert second["id"] > first["id"]


# ── Occurrences ──────────────────────────────────────────────────────────────

async def test_occurrences_across_the_archive(archive):
    await add_glossary_entry("Quorvex", ["Korvex", "Nirgendwo"])
    await add_glossary_entry("Zephyrine", [])
    (pair,) = await glossary_occurrences()
    assert (pair["term"], pair["form"], pair["here"]) == ("Quorvex", "Korvex", None)
    assert pair["archive"]["count"] == 3
    assert {(t["id"], t["count"]) for t in pair["archive"]["transcripts"]} == {("alpha", 2), ("beta", 1)}
    assert pair["archive"]["examples"][0]["match"].lower() == "korvex"


async def test_occurrences_for_one_transcript_also_give_the_archive_total(archive):
    await add_glossary_entry("Quorvex", ["Korvex"])
    (pair,) = await glossary_occurrences("beta")
    assert pair["here"]["count"] == 1
    assert pair["here"]["examples"] == [
        {"before": "Ohne ", "match": "Korvex", "after": " geht nichts.", "start": 0.0}]
    assert pair["archive"]["count"] == 3


async def test_occurrences_list_nothing_for_a_transcript_without_matches(archive):
    await add_glossary_entry("Quorvex", ["Korvex"])
    assert await glossary_occurrences("gamma") == []
    assert await glossary_occurrences("no-such-entry") is None


async def test_a_damaged_transcript_does_not_stop_the_lookup(archive):
    """Valid JSON whose words are not objects, as a hand-edited or partly
    written row could hold."""
    await add_glossary_entry("Quorvex", ["Korvex"])
    async with aiosqlite.connect(db_module.DB_PATH) as db:
        await db.execute("UPDATE archive SET result_json = ? WHERE id = 'gamma'",
                         ('[{"speaker": "SPEAKER_00", "text": "Korvex", "words": ["Korvex"]}]',))
        await db.commit()
    (pair,) = await glossary_occurrences()
    assert {t["id"] for t in pair["archive"]["transcripts"]} == {"alpha", "beta"}
    assert await glossary_occurrences("gamma") == []


async def test_looking_for_occurrences_changes_nothing(archive):
    await add_glossary_entry("Quorvex", ["Korvex"])
    await glossary_occurrences()
    await glossary_occurrences("alpha")
    assert await _segments("alpha") == ALPHA
    assert await list_replacements() == []


# ── Replace and undo ─────────────────────────────────────────────────────────

async def test_replace_in_one_transcript_updates_text_words_and_search(archive):
    assert await _search_ids("Quorvex") == set()

    result = await apply_replacement("Korvex", "Quorvex", entry_id="alpha", expect=2)

    assert result["count"] == 2
    assert result["entries"] == [{"id": "alpha", "filename": "alpha.m4a", "count": 2}]
    segs = await _segments("alpha")
    assert [s["text"] for s in segs] == ["Der Quorvex ist neu.", "Ja, der Quorvex, genau."]
    word = segs[1]["words"][2]
    assert word["word"] == " Quorvex,"
    assert (word["start"], word["end"]) == (ALPHA[1]["words"][2]["start"], ALPHA[1]["words"][2]["end"])
    assert word["original"] == [ALPHA[1]["words"][2]]
    assert word["replacement"] == result["id"]
    # The search index follows; the other transcript was not asked for.
    assert await _search_ids("Quorvex") == {"alpha"}
    assert await _search_ids("Korvex") == {"beta"}
    assert await _segments("beta") == BETA


async def test_replace_everywhere(archive):
    result = await apply_replacement("Korvex", "Quorvex", expect=3)
    assert result["count"] == 3
    assert {e["id"] for e in result["entries"]} == {"alpha", "beta"}
    assert await _search_ids("Korvex") == set()
    assert await _search_ids("Quorvex") == {"alpha", "beta"}
    assert await _segments("gamma") == GAMMA
    (logged,) = await list_replacements()
    assert (logged["id"], logged["wrong_form"], logged["term"], logged["count"], logged["transcripts"]) == (
        result["id"], "Korvex", "Quorvex", 3, 2)


async def test_replace_refuses_when_the_count_is_not_the_confirmed_one(archive):
    """The user confirmed 2; a third match has appeared since. Nothing may change."""
    with pytest.raises(ReplacementChanged) as exc:
        await apply_replacement("Korvex", "Quorvex", expect=2)
    assert exc.value.count == 3
    assert await _segments("alpha") == ALPHA
    assert await _segments("beta") == BETA
    assert await list_replacements() == []


async def test_replace_with_nothing_to_do_logs_nothing(archive):
    result = await apply_replacement("Nirgendwo", "Irgendwo")
    assert result == {"id": None, "count": 0, "entries": []}
    assert await list_replacements() == []
    assert await apply_replacement("Korvex", "Quorvex", entry_id="no-such-entry") is None


async def test_a_failing_write_leaves_every_transcript_and_the_log_untouched(archive, monkeypatch):
    """All transcripts of one replacement change together or not at all."""
    real = db_module._fts_upsert
    calls = []

    async def failing(db, entry_id, filename, transcript):
        calls.append(entry_id)
        if len(calls) == 2:
            raise RuntimeError("disk full")
        await real(db, entry_id, filename, transcript)

    monkeypatch.setattr(db_module, "_fts_upsert", failing)
    with pytest.raises(RuntimeError):
        await apply_replacement("Korvex", "Quorvex", expect=3)
    monkeypatch.setattr(db_module, "_fts_upsert", real)

    assert len(calls) == 2                       # the first transcript had been written
    assert await _segments("alpha") == ALPHA
    assert await _segments("beta") == BETA
    assert await _search_ids("Quorvex") == set()
    assert await _search_ids("Korvex") == {"alpha", "beta"}
    assert await list_replacements() == []


async def test_undo_restores_text_words_and_search(archive):
    result = await apply_replacement("Korvex", "Quorvex", expect=3)

    undone = await undo_replacement(result["id"])

    assert (undone["count"], undone["already_undone"]) == (3, False)
    assert await _segments("alpha") == ALPHA
    assert await _segments("beta") == BETA
    assert await _search_ids("Quorvex") == set()
    assert await _search_ids("Korvex") == {"alpha", "beta"}
    assert await list_replacements() == []


async def test_undo_twice_is_harmless(archive):
    result = await apply_replacement("Korvex", "Quorvex", expect=3)
    await undo_replacement(result["id"])
    again = await undo_replacement(result["id"])
    assert (again["count"], again["already_undone"]) == (0, True)
    assert await _segments("alpha") == ALPHA
    assert await undo_replacement(987654) is None


async def test_undo_leaves_a_later_replacement_in_place(archive):
    first = await apply_replacement("Korvex", "Quorvex", expect=3)
    second = await apply_replacement("neu", "brandneu", entry_id="alpha", expect=1)

    await undo_replacement(first["id"])

    assert [s["text"] for s in await _segments("alpha")] == [
        "Der Korvex ist brandneu.", "Ja, der korvex, genau."]
    assert [r["id"] for r in await list_replacements()] == [second["id"]]


async def test_undo_skips_a_transcript_that_was_deleted_meanwhile(archive):
    result = await apply_replacement("Korvex", "Quorvex", expect=3)
    await db_module.delete_archive_entry("alpha")
    undone = await undo_replacement(result["id"])
    assert undone["count"] == 1
    assert await _segments("beta") == BETA


# ── HTTP ─────────────────────────────────────────────────────────────────────

class TestGlossaryApi:
    def test_empty_glossary(self, client):
        body = client.get("/glossary").json()
        assert body["entries"] == []
        assert body["prompt"]["sent"] == 0 and body["prompt"]["max_tokens"] > 0

    def test_add_update_delete(self, client):
        r = client.post("/glossary", json={"term": " Quorvex ", "wrong_forms": ["Korvex", "korvex"]})
        assert r.status_code == 201
        entry = r.json()
        assert (entry["term"], entry["wrong_forms"]) == ("Quorvex", ["Korvex"])

        r = client.put(f"/glossary/{entry['id']}", json={"term": "Quorvex", "wrong_forms": ["Korvex", "Chorwex"]})
        assert r.status_code == 200
        (listed,) = client.get("/glossary").json()["entries"]
        assert listed == {"id": entry["id"], "term": "Quorvex", "wrong_forms": ["Korvex", "Chorwex"], "in_prompt": True}

        assert client.delete(f"/glossary/{entry['id']}").status_code == 200
        assert client.get("/glossary").json()["entries"] == []
        assert client.delete(f"/glossary/{entry['id']}").status_code == 404

    @pytest.mark.parametrize("body", [
        {},
        {"term": ""},
        {"term": "x" * 200},
        {"term": "Quorvex", "wrong_forms": "Korvex"},
        {"term": "Quorvex", "wrong_forms": ["Quorvex"]},
        {"term": "?!"},
    ])
    def test_invalid_entries_are_refused_with_a_reason(self, client, body):
        r = client.post("/glossary", json=body)
        assert r.status_code == 400
        assert r.json()["error"]
        assert client.get("/glossary").json()["entries"] == []

    def test_a_body_that_is_not_an_object_is_refused(self, client):
        assert client.post("/glossary", json=["Quorvex"]).status_code == 422

    def test_duplicate_terms_are_a_conflict(self, client):
        first = client.post("/glossary", json={"term": "Quorvex"}).json()
        other = client.post("/glossary", json={"term": "Zephyrine"}).json()
        assert client.post("/glossary", json={"term": "quorvex"}).status_code == 409
        assert client.put(f"/glossary/{other['id']}", json={"term": "QUORVEX"}).status_code == 409
        # An entry does not conflict with itself.
        assert client.put(f"/glossary/{first['id']}", json={"term": "QuorVex"}).status_code == 200

    def test_update_of_a_missing_entry(self, client):
        assert client.put("/glossary/41", json={"term": "Quorvex"}).status_code == 404
        assert client.put("/glossary/abc", json={"term": "Quorvex"}).status_code == 422

    def test_an_id_too_large_for_the_database_is_simply_not_found(self, client):
        """SQLite cannot bind an integer beyond 64 bits; that used to surface
        as a 500 instead of the 404 any other unknown id gets."""
        huge = 10**30
        assert client.delete(f"/glossary/{huge}").status_code == 404
        assert client.put(f"/glossary/{huge}", json={"term": "Quorvex"}).status_code == 404
        assert client.post(f"/glossary/{huge}/replace", json={"form": "Korvex", "expect": 1}).status_code == 404
        assert client.post(f"/glossary/replacements/{huge}/undo").status_code == 404
        assert client.post("/glossary/replacements/-3/undo").status_code == 404

    def test_the_same_term_in_another_unicode_spelling_is_a_conflict(self, client):
        assert client.post("/glossary", json={"term": "Qu\u0308rvex"}).status_code == 201     # decomposed
        assert client.post("/glossary", json={"term": "Q\u00fcrvex"}).status_code == 409      # composed

    def test_the_list_says_which_terms_fit_the_decoder_prompt(self, client):
        for i in range(40):
            assert client.post("/glossary", json={"term": f"Quorvex Zephyrine Almendro {i}"}).status_code == 201
        body = client.get("/glossary").json()
        sent = body["prompt"]["sent"]
        assert 0 < sent < 40
        assert body["prompt"]["tokens"] <= body["prompt"]["max_tokens"]
        assert [e["in_prompt"] for e in body["entries"]] == [True] * sent + [False] * (40 - sent)

    def test_state_changing_routes_are_closed_to_other_sites(self, client):
        foreign = {"Origin": "https://evil.example"}
        assert client.post("/glossary", json={"term": "Quorvex"}, headers=foreign).status_code == 403
        assert client.post("/glossary/1/replace", json={}, headers=foreign).status_code == 403
        assert client.post("/glossary/replacements/1/undo", headers=foreign).status_code == 403
        assert client.get("/glossary").json()["entries"] == []


class TestReplaceApi:
    @pytest.fixture
    async def pair(self, client):
        await save_transcription("alpha", "alpha.m4a", ALPHA)
        await save_transcription("beta", "beta.m4a", BETA)
        return client.post("/glossary", json={"term": "Quorvex", "wrong_forms": ["Korvex"]}).json()["id"]

    def test_occurrences(self, client, pair):
        (here,) = client.get("/glossary/occurrences", params={"entry_id": "alpha"}).json()["pairs"]
        assert (here["glossary_id"], here["here"]["count"], here["archive"]["count"]) == (pair, 2, 3)
        (everywhere,) = client.get("/glossary/occurrences").json()["pairs"]
        assert everywhere["here"] is None and everywhere["archive"]["count"] == 3
        assert client.get("/glossary/occurrences", params={"entry_id": "nope"}).status_code == 404

    async def test_replace_needs_the_confirmed_count(self, client, pair):
        for body in ({"form": "Korvex"},
                     {"form": "Korvex", "expect": 0},
                     {"form": "Korvex", "expect": "3"},
                     {"form": "Korvex", "expect": True},
                     {"form": "Korvex", "expect": 3, "entry_id": 5}):
            assert client.post(f"/glossary/{pair}/replace", json=body).status_code == 400, body
        assert await _segments("alpha") == ALPHA

    async def test_replace_only_takes_a_wrong_form_of_that_entry(self, client, pair):
        r = client.post(f"/glossary/{pair}/replace", json={"form": "der", "expect": 2})
        assert r.status_code == 400
        assert client.post("/glossary/999/replace", json={"form": "Korvex", "expect": 3}).status_code == 404
        assert await _segments("alpha") == ALPHA

    async def test_a_term_edited_since_it_was_shown_replaces_nothing(self, client, pair):
        """The page sends the term the user confirmed. If the entry was edited
        in another tab since, replacing would write a term nobody confirmed."""
        shown = {"form": "Korvex", "term": "Quorvex", "expect": 3}
        assert client.put(f"/glossary/{pair}", json={"term": "Quorvex Zwei", "wrong_forms": ["Korvex"]}).status_code == 200

        r = client.post(f"/glossary/{pair}/replace", json=shown)

        assert r.status_code == 409
        assert r.json()["term"] == "Quorvex Zwei"
        assert await _segments("alpha") == ALPHA and await _segments("beta") == BETA
        assert client.get("/glossary/replacements").json()["replacements"] == []
        # With the term as it is now, the same request goes through.
        r = client.post(f"/glossary/{pair}/replace", json={**shown, "term": "Quorvex Zwei"})
        assert r.status_code == 200 and r.json()["term"] == "Quorvex Zwei"
        assert (await _segments("beta"))[0]["text"] == "Ohne Quorvex Zwei geht nichts."

    async def test_a_stale_count_replaces_nothing_and_reports_the_current_one(self, client, pair):
        r = client.post(f"/glossary/{pair}/replace", json={"form": "Korvex", "expect": 5})
        assert r.status_code == 409
        assert r.json()["count"] == 3
        assert await _segments("alpha") == ALPHA and await _segments("beta") == BETA

    async def test_replace_in_one_transcript_then_undo(self, client, pair):
        r = client.post(f"/glossary/{pair}/replace", json={"form": "Korvex", "expect": 2, "entry_id": "alpha"})
        assert r.status_code == 200
        done = r.json()
        assert (done["count"], done["wrong_form"], done["term"]) == (2, "Korvex", "Quorvex")
        assert client.get("/archive/alpha").json()["segments"][0]["text"] == "Der Quorvex ist neu."
        assert "Quorvex" in client.get("/archive/alpha/download/txt").text
        assert await _segments("beta") == BETA
        assert [x["id"] for x in client.get("/glossary/replacements").json()["replacements"]] == [done["id"]]

        r = client.post(f"/glossary/replacements/{done['id']}/undo")
        assert r.status_code == 200 and r.json()["count"] == 2
        assert await _segments("alpha") == ALPHA
        assert client.get("/glossary/replacements").json()["replacements"] == []

    async def test_replace_everywhere(self, client, pair):
        r = client.post(f"/glossary/{pair}/replace", json={"form": "Korvex", "expect": 3, "entry_id": None})
        assert r.status_code == 200 and r.json()["count"] == 3
        assert client.get("/glossary/occurrences").json()["pairs"] == []

    def test_replace_in_a_missing_transcript(self, client, pair):
        r = client.post(f"/glossary/{pair}/replace", json={"form": "Korvex", "expect": 1, "entry_id": "nope"})
        assert r.status_code == 404

    def test_undo_of_an_unknown_replacement(self, client):
        assert client.post("/glossary/replacements/12345/undo").status_code == 404

    async def test_a_finished_job_still_in_memory_serves_the_replaced_text(self, client, pair, monkeypatch):
        """/result/{id} serves a finished job from memory for an hour; that
        copy must not go on showing the text from before the replacement."""
        job = Job("alpha", "alpha.m4a")
        job.result = json.loads(json.dumps(ALPHA))
        job.publish({"stage": "done", "pct": 100, "message": "Done!"})
        monkeypatch.setitem(main_module.jobs, "alpha", job)

        done = client.post(f"/glossary/{pair}/replace",
                           json={"form": "Korvex", "expect": 2, "entry_id": "alpha"}).json()
        assert "Quorvex" in client.get("/result/alpha/txt").text
        assert "Korvex" not in client.get("/result/alpha/txt").text

        client.post(f"/glossary/replacements/{done['id']}/undo")
        assert "Korvex" in client.get("/result/alpha/txt").text
