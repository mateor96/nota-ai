"""Tests for app.main — every HTTP endpoint exposed by the FastAPI app.

Uses FastAPI's TestClient against the in-process app with monkeypatched
storage paths (see conftest.py). Heavy collaborators (LLM providers, the
transcription pipeline) are stubbed at module level via monkeypatch.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import AsyncGenerator

import httpx
import pytest
import respx

from app import db as db_module
from app import main as main_module
from app.services.exceptions import ProviderUnavailableError

from .conftest import BASE_URL, SAMPLE_SEGMENTS


# ── helpers ──────────────────────────────────────────────────────────────────

async def _insert_entry(entry_id: str, filename: str = "f.mp3", audio_ext: str | None = None) -> None:
    await db_module.save_transcription(entry_id, filename, SAMPLE_SEGMENTS, audio_ext=audio_ext)


# ── /archive list and entry ───────────────────────────────────────────────────

class TestArchive:
    async def test_archive_list_empty(self, client):
        r = client.get("/archive")
        assert r.status_code == 200
        assert r.json() == []

    async def test_archive_list_returns_summary_flag(self, client):
        await _insert_entry("a")
        r = client.get("/archive")
        assert r.json()[0]["has_summary"] == 0

    async def test_archive_get_returns_full_entry(self, client):
        await _insert_entry("a", filename="meeting.mp3", audio_ext=".mp3")
        r = client.get("/archive/a")
        assert r.status_code == 200
        body = r.json()
        assert body["filename"]  == "meeting.mp3"
        assert body["audio_ext"] == ".mp3"
        assert body["segments"]  == SAMPLE_SEGMENTS

    async def test_archive_get_missing_returns_404(self, client):
        r = client.get("/archive/nope")
        assert r.status_code == 404

    async def test_archive_get_carries_the_reading_layout(self, client):
        # A monologue with a pause in it and a listener's "Mhm.": stored as
        # three speaker turns, laid out as one block of two paragraphs.
        def turn(speaker, tokens, start, pause_before=None):
            words, t = [], start
            for k, token in enumerate(tokens):
                if k == pause_before:
                    t += 2.0
                words.append({"word": " " + token, "start": round(t, 2), "end": round(t + 0.3, 2), "speaker": speaker})
                t += 0.4
            return {"speaker": speaker, "start": words[0]["start"], "end": words[-1]["end"],
                    "text": "".join(w["word"] for w in words).strip(), "words": words}

        first = [f"a{k}" for k in range(15)] + ["ende."]
        second = ["B0"] + [f"b{k}" for k in range(1, 19)] + ["schluss."]
        segments = [
            turn("SPEAKER_00", ["Also", "wir", "fangen", "an", "und"], 0.0),
            turn("SPEAKER_01", ["Mhm."], 2.1),
            turn("SPEAKER_00", first + second, 2.6, pause_before=len(first)),
        ]
        await db_module.save_transcription("a", "talk.mp3", segments)

        body = client.get("/archive/a").json()

        assert body["segments"] == segments              # stored turns, untouched
        (block,) = body["layout"]
        assert block["speaker"] == "SPEAKER_00" and block["start"] == 0.0
        assert [p["runs"] for p in block["paragraphs"]] == [
            [{"segment": 0, "from": 0, "to": 5, "speaker": "SPEAKER_00"},
             {"segment": 1, "from": 0, "to": 1, "speaker": "SPEAKER_01"},
             {"segment": 2, "from": 0, "to": 16, "speaker": "SPEAKER_00"}],
            [{"segment": 2, "from": 16, "to": 36, "speaker": "SPEAKER_00"}],
        ]
        assert block["paragraphs"][1]["start"] == segments[2]["words"][16]["start"]
        # The layout is derived per request: the stored row holds only the turns.
        assert (await db_module.get_archive_entry("a")).get("layout") is None

    async def test_archive_get_lays_out_an_entry_without_segments(self, client):
        await db_module.save_transcription("a", "noise.mp3", [])
        assert client.get("/archive/a").json()["layout"] == []


# ── /archive/{id}/audio ───────────────────────────────────────────────────────

class TestArchiveAudio:
    async def test_legacy_entry_with_no_audio_ext_returns_404(self, client):
        await _insert_entry("a")  # no audio_ext
        r = client.get("/archive/a/audio")
        assert r.status_code == 404

    async def test_returns_404_when_file_missing_on_disk(self, client):
        await _insert_entry("a", audio_ext=".mp3")
        # Note: the file was never written to AUDIO_DIR
        r = client.get("/archive/a/audio")
        assert r.status_code == 404

    async def test_returns_file_with_correct_mime_m4a(self, client, storage: Path):
        await _insert_entry("a", audio_ext=".m4a")
        (db_module.AUDIO_DIR / "a.m4a").write_bytes(b"fake-m4a-bytes")
        r = client.get("/archive/a/audio")
        assert r.status_code == 200
        assert r.headers["content-type"] == "audio/mp4"
        assert r.content == b"fake-m4a-bytes"

    async def test_returns_file_with_correct_mime_webm(self, client):
        await _insert_entry("a", audio_ext=".webm")
        (db_module.AUDIO_DIR / "a.webm").write_bytes(b"webm-bytes")
        r = client.get("/archive/a/audio")
        assert r.headers["content-type"] == "audio/webm"

    async def test_returns_file_with_correct_mime_mp3(self, client):
        await _insert_entry("a", audio_ext=".mp3")
        (db_module.AUDIO_DIR / "a.mp3").write_bytes(b"mp3-bytes")
        r = client.get("/archive/a/audio")
        assert r.headers["content-type"] == "audio/mpeg"

    async def test_returns_file_with_correct_mime_wav(self, client):
        await _insert_entry("a", audio_ext=".wav")
        (db_module.AUDIO_DIR / "a.wav").write_bytes(b"wav")
        r = client.get("/archive/a/audio")
        assert r.headers["content-type"] == "audio/wav"

    async def test_returns_404_for_missing_entry(self, client):
        r = client.get("/archive/missing-id/audio")
        assert r.status_code == 404


# ── /archive/{id}/download/{fmt} ──────────────────────────────────────────────

class TestArchiveDownload:
    async def test_download_txt(self, client):
        await _insert_entry("a")
        r = client.get("/archive/a/download/txt")
        assert r.status_code == 200
        assert "SPEAKER_00" in r.text

    async def test_download_json(self, client):
        await _insert_entry("a")
        r = client.get("/archive/a/download/json")
        body = r.json()
        assert "speakers" in body
        assert "segments" in body

    async def test_download_srt_has_timestamps(self, client):
        await _insert_entry("a")
        r = client.get("/archive/a/download/srt")
        assert "-->" in r.text

    async def test_download_markdown_has_bold_speaker(self, client):
        await _insert_entry("a")
        r = client.get("/archive/a/download/md")
        assert "**SPEAKER_00**" in r.text

    async def test_downloads_follow_the_reading_layout(self, client):
        # A listener's "Mhm." inside a running turn is exported in place, not
        # as three separate turns.
        def turn(speaker, text, start):
            words = [{"word": " " + t, "start": start + 0.4 * k, "end": start + 0.4 * k + 0.3, "speaker": speaker}
                     for k, t in enumerate(text.split())]
            return {"speaker": speaker, "start": words[0]["start"], "end": words[-1]["end"],
                    "text": text, "words": words}

        await db_module.save_transcription("a", "talk.mp3", [
            turn("SPEAKER_00", "Wir fangen jetzt an und", 0.0),
            turn("SPEAKER_01", "Mhm.", 2.1),
            turn("SPEAKER_00", "machen dann gleich weiter.", 2.6),
        ])
        assert client.get("/archive/a/download/txt").text == \
            "SPEAKER_00: Wir fangen jetzt an und [SPEAKER_01: Mhm.] machen dann gleich weiter."
        assert client.get("/archive/a/download/md").text == \
            "**SPEAKER_00** `00:00`: Wir fangen jetzt an und *(SPEAKER_01: Mhm.)* machen dann gleich weiter."
        assert [p["text"] for p in client.get("/archive/a/download/json").json()["paragraphs"]] == \
            ["Wir fangen jetzt an und machen dann gleich weiter."]
        assert client.get("/archive/a/download/srt").text.count("-->") == 3

    async def test_download_unknown_format_returns_400(self, client):
        await _insert_entry("a")
        r = client.get("/archive/a/download/xml")
        assert r.status_code == 400

    async def test_download_missing_entry_returns_404(self, client):
        r = client.get("/archive/missing/download/txt")
        assert r.status_code == 404


# ── PATCH /archive/{id}/rename and /names ────────────────────────────────────

class TestArchiveMutations:
    async def test_rename_updates_filename(self, client):
        await _insert_entry("a", filename="old.mp3")
        r = client.patch("/archive/a/rename", json={"filename": "new.mp3"})
        assert r.status_code == 200
        entry = await db_module.get_archive_entry("a")
        assert entry["filename"] == "new.mp3"

    async def test_rename_missing_returns_404(self, client):
        r = client.patch("/archive/missing/rename", json={"filename": "x"})
        assert r.status_code == 404

    async def test_save_speaker_names_persists(self, client):
        await _insert_entry("a")
        r = client.patch("/archive/a/names", json={"SPEAKER_00": "Mateo"})
        assert r.status_code == 200
        entry = await db_module.get_archive_entry("a")
        assert entry["speaker_names"] == {"SPEAKER_00": "Mateo"}

    async def test_save_speaker_names_missing_returns_404(self, client):
        r = client.patch("/archive/missing/names", json={"x": "y"})
        assert r.status_code == 404


# ── DELETE /archive/{id} ──────────────────────────────────────────────────────

class TestArchiveDelete:
    async def test_delete_removes_entry(self, client):
        await _insert_entry("a")
        r = client.delete("/archive/a")
        assert r.status_code == 200
        assert await db_module.get_archive_entry("a") is None

    async def test_delete_also_removes_audio_file(self, client):
        await _insert_entry("a", audio_ext=".mp3")
        audio = db_module.AUDIO_DIR / "a.mp3"
        audio.write_bytes(b"data")
        r = client.delete("/archive/a")
        assert r.status_code == 200
        assert not audio.exists()

    async def test_delete_missing_returns_404(self, client):
        r = client.delete("/archive/missing")
        assert r.status_code == 404


# ── /settings ─────────────────────────────────────────────────────────────────

class TestSettings:
    async def test_get_returns_defaults_when_empty(self, client):
        r = client.get("/settings")
        body = r.json()
        assert body["provider"] == "lmstudio"
        assert body["base_url"] == "http://localhost:1234"
        assert body["api_key_set"] is False
        assert "api_key" not in body  # never expose the raw key

    async def test_get_reports_api_key_set_true_when_saved(self, client):
        await db_module.save_settings("anthropic", "", "claude-sonnet-4-6", "sk-abc")
        r = client.get("/settings")
        body = r.json()
        assert body["api_key_set"] is True
        assert "api_key" not in body  # mask, do not return the actual key

    async def test_post_settings_roundtrip(self, client):
        r = client.post("/settings", json={
            "provider": "ollama",
            "base_url": "http://localhost:11434",
            "model":    "llama3.2:3b",
            "api_key":  "",
        })
        assert r.status_code == 200
        body = client.get("/settings").json()
        assert body["provider"] == "ollama"
        assert body["model"]    == "llama3.2:3b"

    async def test_post_settings_ignores_unwhitelisted_fields(self, client):
        """Arbitrary keys should not be persisted — protects against accidents."""
        r = client.post("/settings", json={
            "provider":   "lmstudio",
            "base_url":   "http://localhost:1234",
            "model":      "",
            "api_key":    "",
            "DROP_TABLE": "archive",  # ignored
            "evil_field": "value",
        })
        assert r.status_code == 200
        # No crash, settings saved correctly
        body = client.get("/settings").json()
        assert body["provider"] == "lmstudio"

    async def test_saving_local_provider_keeps_stored_api_key(self, client):
        """The exact body the settings dialog posts with a local provider
        selected. It used to delete the cloud key from the keychain."""
        await db_module.save_settings("anthropic", "", "claude-sonnet-4-6", "sk-stored")
        r = client.post("/settings", json={
            "provider": "lmstudio", "base_url": "http://localhost:1234", "model": "local-model",
            "api_key": "", "prompt_style": "meeting", "custom_prompt": "",
        })
        assert r.status_code == 200
        assert client.get("/settings").json()["api_key_set"] is True
        assert (await db_module.get_settings())["api_key"] == "sk-stored"
        assert (await db_module.get_settings())["provider"] == "lmstudio"

    @pytest.mark.parametrize("extra", [
        {},                                   # field omitted (dialog: key untouched)
        {"api_key": ""},                      # blank field
        {"api_key": None},                    # null must not become the string "None"
        {"api_key": 0},
        {"clear_api_key": False},
        {"clear_api_key": "true"},            # only a real JSON true clears
        {"clear_api_key": 1},
        {"api_key": "", "clear_api_key": None},
        {"api_key": "   \n"},                 # nothing but whitespace is no key
    ])
    async def test_stored_api_key_survives_any_save_that_does_not_ask_to_clear(self, client, extra):
        await db_module.save_settings("anthropic", "", "claude-sonnet-4-6", "sk-stored")
        r = client.post("/settings", json={"provider": "openai", "model": "gpt-4.1", "base_url": ""} | extra)
        assert r.status_code == 200
        assert (await db_module.get_settings())["api_key"] == "sk-stored"

    async def test_new_api_key_replaces_stored_one(self, client):
        await db_module.save_settings("anthropic", "", "claude-sonnet-4-6", "sk-stored")
        client.post("/settings", json={"provider": "anthropic", "api_key": "sk-new"})
        assert (await db_module.get_settings())["api_key"] == "sk-new"

    async def test_pasted_api_key_is_stored_without_surrounding_whitespace(self, client):
        client.post("/settings", json={"provider": "anthropic", "api_key": "  sk-pasted\n"})
        assert (await db_module.get_settings())["api_key"] == "sk-pasted"

    async def test_clear_api_key_flag_removes_stored_key(self, client):
        await db_module.save_settings("anthropic", "", "claude-sonnet-4-6", "sk-stored")
        r = client.post("/settings", json={"provider": "anthropic", "api_key": "", "clear_api_key": True})
        assert r.status_code == 200
        assert client.get("/settings").json()["api_key_set"] is False
        assert (await db_module.get_settings())["api_key"] == ""
        # The other settings were saved as usual.
        assert (await db_module.get_settings())["provider"] == "anthropic"

    async def test_test_endpoint_uses_saved_key_when_blank(self, client, monkeypatch):
        """If the client sends an empty api_key, the test should fall back to the saved one."""
        await db_module.save_settings("anthropic", "", "claude-sonnet-4-6", "sk-stored")
        captured = {}

        def fake_get_summarizer(cfg):
            captured["cfg"] = cfg
            class S:
                async def check_health(self): return True
            return S()
        monkeypatch.setattr(main_module, "get_summarizer", fake_get_summarizer)

        r = client.post("/settings/test", json={"provider": "anthropic"})  # no api_key
        assert r.status_code == 200
        assert captured["cfg"]["api_key"] == "sk-stored"

    async def test_test_endpoint_returns_ok_when_provider_healthy(self, client, monkeypatch):
        class S:
            async def check_health(self): return True
        monkeypatch.setattr(main_module, "get_summarizer", lambda cfg: S())
        r = client.post("/settings/test", json={"provider": "lmstudio", "base_url": "http://localhost:1234"})
        body = r.json()
        assert body["ok"] is True
        assert body["message"] == "Connected"

    async def test_test_endpoint_returns_unreachable_on_false_health(self, client, monkeypatch):
        class S:
            async def check_health(self): return False
        monkeypatch.setattr(main_module, "get_summarizer", lambda cfg: S())
        r = client.post("/settings/test", json={"provider": "lmstudio"})
        body = r.json()
        assert body["ok"] is False
        assert "Not reachable" in body["message"]

    async def test_test_endpoint_returns_error_on_provider_exception(self, client, monkeypatch):
        def raiser(cfg):
            raise ProviderUnavailableError("server is down", provider="lmstudio")
        monkeypatch.setattr(main_module, "get_summarizer", raiser)
        r = client.post("/settings/test", json={"provider": "lmstudio"})
        body = r.json()
        assert body["ok"] is False
        assert "server is down" in body["message"]


# ── /models ───────────────────────────────────────────────────────────────────

class TestModels:
    @pytest.mark.parametrize("provider", ["anthropic", "openai", "gemini"])
    def test_cloud_models_without_a_key_are_built_in(self, client, provider):
        body = client.post("/models", json={"provider": provider}).json()
        assert body["models"] == main_module.CLOUD_MODELS[provider]
        assert body["default"] in body["models"]

    @pytest.fixture
    def asked_with(self, monkeypatch):
        """The (provider, key) pairs model lists were requested with."""
        calls = []

        async def fake(provider, api_key):
            calls.append((provider, api_key))
            return {"models": []}
        monkeypatch.setattr(main_module, "list_cloud_models", fake)
        return calls

    async def test_cloud_models_use_the_typed_key_before_the_stored_one(self, client, asked_with):
        await db_module.save_settings("openai", "", "", "sk-stored")
        client.post("/models", json={"provider": "openai", "api_key": " sk-typed "})
        client.post("/models", json={"provider": "openai"})
        assert asked_with == [("openai", "sk-typed"), ("openai", "sk-stored")]

    async def test_stored_key_is_not_sent_to_another_provider(self, client, asked_with):
        """Clicking through the provider tiles asks for each one's models."""
        await db_module.save_settings("openai", "", "", "sk-stored")
        client.post("/models", json={"provider": "gemini"})
        client.post("/models", json={"provider": "anthropic"})
        assert asked_with == [("gemini", ""), ("anthropic", "")]

    @respx.mock
    def test_lmstudio_fetches_live_models(self, client):
        respx.get("http://localhost:1234/v1/models").mock(
            return_value=httpx.Response(200, json={
                "data": [{"id": "qwen3-vl"}, {"id": "gemma-3-4b"}],
            })
        )
        r = client.post("/models", json={"provider": "lmstudio", "base_url": "http://localhost:1234"})
        body = r.json()
        assert body["models"] == ["qwen3-vl", "gemma-3-4b"]
        assert "error" not in body

    @respx.mock
    def test_lmstudio_filters_out_embedding_models(self, client):
        respx.get("http://localhost:1234/v1/models").mock(
            return_value=httpx.Response(200, json={
                "data": [
                    {"id": "qwen3-vl-30b"},
                    {"id": "text-embedding-nomic-embed-text-v1.5"},
                    {"id": "gemma-3-4b"},
                ],
            })
        )
        r = client.post("/models", json={"provider": "lmstudio", "base_url": "http://localhost:1234"})
        models = r.json()["models"]
        assert models == ["qwen3-vl-30b", "gemma-3-4b"]

    @respx.mock
    def test_ollama_filters_out_embedding_models(self, client):
        respx.get("http://localhost:11434/api/tags").mock(
            return_value=httpx.Response(200, json={
                "models": [
                    {"name": "llama3.2:3b"},
                    {"name": "nomic-embed-text:latest"},
                    {"name": "mxbai-embed-large"},
                ],
            })
        )
        r = client.post("/models", json={"provider": "ollama", "base_url": "http://localhost:11434"})
        assert r.json()["models"] == ["llama3.2:3b"]

    @respx.mock
    def test_lmstudio_unreachable_returns_error_message(self, client):
        respx.get("http://localhost:1234/v1/models").mock(side_effect=httpx.ConnectError("nope"))
        r = client.post("/models", json={"provider": "lmstudio", "base_url": "http://localhost:1234"})
        body = r.json()
        assert body["models"] == []
        assert "Cannot reach LM Studio" in body["error"]

    @respx.mock
    def test_ollama_fetches_live_models(self, client):
        respx.get("http://localhost:11434/api/tags").mock(
            return_value=httpx.Response(200, json={
                "models": [{"name": "llama3.2:3b"}, {"name": "qwen2.5:7b"}],
            })
        )
        r = client.post("/models", json={"provider": "ollama", "base_url": "http://localhost:11434"})
        assert r.json()["models"] == ["llama3.2:3b", "qwen2.5:7b"]

    @respx.mock
    def test_ollama_unreachable_returns_error_message(self, client):
        respx.get("http://localhost:11434/api/tags").mock(side_effect=httpx.ConnectError("nope"))
        r = client.post("/models", json={"provider": "ollama", "base_url": "http://localhost:11434"})
        assert "Cannot reach Ollama" in r.json()["error"]

    def test_unknown_provider_returns_empty_list(self, client):
        r = client.post("/models", json={"provider": "made-up"})
        assert r.json() == {"models": []}


# ── /summarize/{id} ──────────────────────────────────────────────────────────

class FakeSummarizer:
    """Answers with `tokens`, or raises. The run itself, with its prompts,
    parts and answers of all kinds, is tested in test_summarize.py."""
    cut_off = False
    max_context = None

    def __init__(self, tokens=None, raises=None):
        self._tokens = tokens or []
        self._raises = raises
        self.prompts_seen: list[str] = []

    def provider_name(self) -> str:
        return "fake/test"

    async def context_window(self):
        return None

    async def stream_chat(self, prompt: str, schema=None) -> AsyncGenerator[str, None]:
        self.prompts_seen.append(prompt)
        if self._raises is not None:
            raise self._raises
        for t in self._tokens:
            yield t


def _parse_sse(text: str):
    """Yield parsed `data:` event payloads from an SSE response body."""
    for line in text.splitlines():
        if line.startswith("data: "):
            yield json.loads(line[6:])


NOTES = json.dumps({"overview": "Two people greet.", "points": [
    {"topic": "Greeting", "text": "They say hello.", "t": "[00:03]", "quote": "Hi, how are you"}]})


class TestSummarize:
    async def test_summarize_missing_entry_returns_404(self, client, monkeypatch):
        monkeypatch.setattr(main_module, "get_summarizer", lambda cfg: FakeSummarizer())
        r = client.get("/summarize/missing")
        assert r.status_code == 404

    async def test_built_in_style_ends_with_a_structured_summary_and_stores_it(self, client, monkeypatch):
        await _insert_entry("a")
        monkeypatch.setattr(main_module, "get_summarizer",
                            lambda cfg: FakeSummarizer(tokens=[NOTES[:40], NOTES[40:]]))
        events = list(_parse_sse(client.get("/summarize/a").text))
        # The raw JSON never reaches the page.
        assert {e["type"] for e in events} == {"stage", "done"}
        summary = events[-1]["summary"]
        assert summary["sections"][0]["items"][0]["quote"] == "Hi, how are you?"
        assert summary["sections"][0]["items"][0]["start"] == 3.0

        assert (await db_module.get_archive_entry("a"))["summary"] == summary
        assert client.get("/archive/a").json()["summary"] == summary
        assert client.get("/summary/a").json() == {"summary": summary}
        assert client.get("/archive").json()[0]["has_summary"] == 1

    async def test_custom_prompt_streams_text_and_stores_it(self, client, monkeypatch):
        await _insert_entry("a")
        await db_module.save_settings("lmstudio", "", "", "", "custom", "In one line:\n{transcript}\nEnd.")
        svc = FakeSummarizer(tokens=["Hello", " world"])
        monkeypatch.setattr(main_module, "get_summarizer", lambda cfg: svc)
        events = [e for e in _parse_sse(client.get("/summarize/a").text) if e["type"] != "stage"]
        assert events == [{"type": "token", "text": "Hello"}, {"type": "token", "text": " world"},
                          {"type": "done", "summary": "Hello world"}]
        assert svc.prompts_seen[0].startswith("In one line:\n[00:00] SPEAKER_00: Hello there")
        assert (await db_module.get_archive_entry("a"))["summary"] == "Hello world"

    async def test_summarize_provider_error_emits_error_event(self, client, monkeypatch):
        await _insert_entry("a")
        await db_module.save_summary("a", "the old one")
        err = ProviderUnavailableError("server is sleeping", provider="lmstudio")
        monkeypatch.setattr(main_module, "get_summarizer", lambda cfg: FakeSummarizer(raises=err))
        r = client.get("/summarize/a")
        events = list(_parse_sse(r.text))
        assert events[-1]["type"] == "error"
        assert "server is sleeping" in events[-1]["message"]
        assert (await db_module.get_archive_entry("a"))["summary"] == "the old one"

    async def test_summarize_invalid_provider_config_returns_400(self, client, monkeypatch):
        await _insert_entry("a")
        def raiser(cfg):
            raise ValueError("Unknown provider: 'banana'")
        monkeypatch.setattr(main_module, "get_summarizer", raiser)
        r = client.get("/summarize/a")
        assert r.status_code == 400

    async def test_summarize_uses_configured_prompt_style(self, client, monkeypatch):
        await _insert_entry("a")
        await db_module.save_settings("lmstudio", "http://localhost:1234", "", "", "call", "")
        svc = FakeSummarizer(tokens=[NOTES])
        monkeypatch.setattr(main_module, "get_summarizer", lambda cfg: svc)
        client.get("/summarize/a").text
        assert "phone call" in svc.prompts_seen[0].lower()


class TestSummaryInDownloads:
    async def test_text_formats_carry_the_summary_and_srt_does_not(self, client):
        await _insert_entry("a")
        bare = {fmt: client.get(f"/archive/a/download/{fmt}").text for fmt in ("txt", "md", "srt", "json")}
        await db_module.save_summary("a", "- The gist.")
        for route in ("/archive/a/download", "/result/a"):
            got = {fmt: client.get(f"{route}/{fmt}").text for fmt in bare}
            assert got["txt"] == "SUMMARY\n\n- The gist.\n\nTRANSCRIPT\n\n" + bare["txt"]
            assert got["md"] == "## Summary\n\n- The gist.\n\n## Transcript\n\n" + bare["md"]
            assert json.loads(got["json"]) == {**json.loads(bare["json"]), "summary": "- The gist."}
            assert got["srt"] == bare["srt"]


# ── /summary/{id} ─────────────────────────────────────────────────────────────

class TestGetSummary:
    async def test_returns_saved_summary(self, client):
        await _insert_entry("a")
        await db_module.save_summary("a", "stored summary")
        r = client.get("/summary/a")
        assert r.json() == {"summary": "stored summary"}

    async def test_returns_null_when_no_summary(self, client):
        await _insert_entry("a")
        r = client.get("/summary/a")
        assert r.json() == {"summary": None}

    async def test_returns_404_for_missing_entry(self, client):
        r = client.get("/summary/missing")
        assert r.status_code == 404


# ── Lifespan + sanity ─────────────────────────────────────────────────────────

class TestLifespan:
    def test_lifespan_initializes_db(self, client):
        """Just hitting the client invokes the lifespan which calls init_db.
        If that fails, the test client setup itself would error."""
        r = client.get("/archive")
        assert r.status_code == 200

    def test_startup_imports_rescued_transcripts(self, storage):
        """A transcript whose archive write failed in the previous run shows
        up in the archive after a restart, audio included."""
        from fastapi.testclient import TestClient

        (storage / "audio" / "job-1.mp3").write_bytes(b"audio")
        rescue = db_module.write_rescue_file("job-1", "meeting.mp3", SAMPLE_SEGMENTS, ".mp3")

        with TestClient(main_module.app, base_url=BASE_URL) as c:
            assert [e["id"] for e in c.get("/archive").json()] == ["job-1"]
            assert c.get("/archive/job-1").json()["segments"] == SAMPLE_SEGMENTS
            assert c.get("/archive/job-1/audio").content == b"audio"
            assert c.get("/result/job-1/txt").status_code == 200
        assert not rescue.exists()

    def test_startup_keeps_uploads_of_a_run_that_was_killed(self, storage):
        """A server killed mid-job runs no failure handling. Its upload must
        still end up where failed uploads are kept, not stay hidden in a
        scratch folder (or, as before, in the system temp dir)."""
        from fastapi.testclient import TestClient

        db_module.UPLOAD_DIR.mkdir()
        (db_module.UPLOAD_DIR / "job-9.webm").write_bytes(b"only copy of a recording")
        (db_module.UPLOAD_DIR / "job-9.webm.wav").write_bytes(b"scratch")

        with TestClient(main_module.app, base_url=BASE_URL) as c:
            assert c.get("/archive").json() == []
            assert (db_module.FAILED_DIR / "interrupted.job-9.webm").read_bytes() == b"only copy of a recording"
            assert [p.name for p in db_module.UPLOAD_DIR.iterdir()] == [".lock"]

    def test_startup_does_not_sweep_uploads_of_another_running_server(self, storage):
        import fcntl
        import os
        from fastapi.testclient import TestClient

        db_module.UPLOAD_DIR.mkdir()
        running = db_module.UPLOAD_DIR / "job-9.webm"
        running.write_bytes(b"being transcribed right now")
        other = os.open(db_module.UPLOAD_DIR / ".lock", os.O_RDWR | os.O_CREAT)
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with TestClient(main_module.app, base_url=BASE_URL) as c:
                assert c.get("/archive").status_code == 200
                assert running.read_bytes() == b"being transcribed right now"
                assert not db_module.FAILED_DIR.exists()
        finally:
            os.close(other)

    def test_startup_survives_a_broken_rescue_file(self, storage):
        from fastapi.testclient import TestClient

        db_module.RESCUE_DIR.mkdir()
        broken = db_module.RESCUE_DIR / "broken.json"
        broken.write_text("{ not json")

        with TestClient(main_module.app, base_url=BASE_URL) as c:
            assert c.get("/archive").json() == []
        assert broken.exists()


# ── Static file mount ────────────────────────────────────────────────────────

class TestStaticFiles:
    """The frontend must serve regardless of where uvicorn was launched from.

    pytest runs from the project root, so a hardcoded `app/static` happens to
    work there. To catch the real bug we chdir into a tmp directory first —
    that simulates `cd /tmp && uvicorn app.main:app`.
    """

    def test_index_served_from_unrelated_cwd(self, storage, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        from fastapi.testclient import TestClient
        from app import main as main_module

        with TestClient(main_module.app, base_url=BASE_URL) as c:
            r = c.get("/")

        assert r.status_code == 200, "index.html should serve regardless of cwd"
        assert "<title>Nota.ai</title>" in r.text

    def test_app_js_served_from_unrelated_cwd(self, storage, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        from fastapi.testclient import TestClient
        from app import main as main_module

        with TestClient(main_module.app, base_url=BASE_URL) as c:
            r = c.get("/app.js")

        assert r.status_code == 200
        assert "EventSource" in r.text  # sanity-check it's actually the real app.js
